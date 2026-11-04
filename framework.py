import itertools
import os
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cluster import simple_kmeans
from config import FrameworkConfig
from encoders import ClusterMLP, SharedSemanticMapper, StructureMLP, build_view_encoder
from losses import compute_total_loss, soft_assign_dec
from metrics import adjusted_rand_index, clustering_accuracy, normalized_mutual_info, purity_score
from schedulers import LossWeightScheduler

try:
    from sklearn.cluster import KMeans as _SKKMeans  # type: ignore
except Exception:  # pragma: no cover
    _SKKMeans = None  # type: ignore


class ViewAttentionFusion(nn.Module):
    """Sample-wise adaptive fusion over view embeddings."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_views: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        z_stack = torch.stack(z_views, dim=1)
        scores = self.scorer(z_stack).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(weights.unsqueeze(-1) * z_stack, dim=1)
        return fused, weights


def _semantic_assignments(
    embeddings: List[torch.Tensor],
    cluster_head: Optional[ClusterMLP],
) -> Optional[List[torch.Tensor]]:
    if cluster_head is None:
        return None
    return [torch.softmax(cluster_head(emb), dim=1) for emb in embeddings]


def _aggregate_semantic_assignments(
    assignments: Optional[List[torch.Tensor]], weights: torch.Tensor
) -> Optional[torch.Tensor]:
    """Eq. (17): use the same sample-wise weights as feature fusion."""
    if assignments is None:
        return None
    stacked = torch.stack(assignments, dim=1)  # [B, V, K]
    return (weights.unsqueeze(-1) * stacked).sum(dim=1)


class MultiViewClusteringFramework:
    """Minimal CSAMVC training framework for the public demo."""

    def __init__(self, cfg: FrameworkConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.total_epochs = max(
            cfg.schedule.pretrain_epochs + cfg.schedule.joint_epochs + cfg.schedule.cluster_epochs,
            1,
        )

        self.autoencoders = nn.ModuleList([build_view_encoder(enc_cfg) for enc_cfg in cfg.encoder_cfgs])
        self.autoencoders.to(self.device)

        projector_out = cfg.encoder_cfgs[0].projector_output
        self.shared_mapper = SharedSemanticMapper(projector_out, cfg.embed_dim).to(self.device)
        self.view_attention = ViewAttentionFusion(embed_dim=cfg.embed_dim).to(self.device)

        self.structure_mlp: Optional[StructureMLP]
        if cfg.use_structure_mlp:
            self.structure_mlp = StructureMLP(
                cfg.embed_dim,
                hidden_dim=cfg.struct_mlp_hidden,
                out_dim=cfg.struct_mlp_out,
            ).to(self.device)
            self.structure_dim = cfg.struct_mlp_out
        else:
            self.structure_mlp = None
            self.structure_dim = cfg.embed_dim

        self.cluster_head: Optional[ClusterMLP] = None
        self.cluster_centers_raw: Optional[torch.Tensor] = None
        self.num_clusters: Optional[int] = None
        self._last_center_update_epoch = -1

        self.loss_weights = {
            "lambda_inst": cfg.lambda_inst,
            "lambda_view": cfg.lambda_view,
            "lambda_cluster": cfg.lambda_cluster,
            "lambda_var": cfg.variance_beta,
            "lambda_global": cfg.lambda_global,
            "lambda_cross": cfg.lambda_cross,
            "lambda_align": cfg.lambda_align,
            "topk_pos": cfg.topk_pos,
            "cluster_dec_scale": cfg.cluster_dec_scale,
            "lambda_ccl": cfg.lambda_ccl,
            "tau_cluster": cfg.tau_cluster,
            "lambda_proto_ccl": cfg.lambda_proto_ccl,
            "tau_proto_ccl": cfg.tau_proto_ccl,
            "dec_alpha": cfg.dec_alpha,
        }
        self.loss_scheduler = LossWeightScheduler(cfg, self.loss_weights)
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler.CosineAnnealingLR] = None

    def _configure_training(self) -> None:
        modules: List[nn.Module] = [
            self.autoencoders,
            self.shared_mapper,
            self.view_attention,
        ]
        if self.structure_mlp is not None:
            modules.append(self.structure_mlp)
        if self.cluster_head is not None:
            modules.append(self.cluster_head)
        params = itertools.chain.from_iterable(module.parameters() for module in modules)
        self.optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.total_epochs,
        )

    def _ensure_cluster_head(self) -> None:
        if self.num_clusters is None or self.cluster_head is not None:
            return
        self.cluster_head = ClusterMLP(
            in_dim=self.cfg.embed_dim,
            hidden_dim=self.cfg.cluster_mlp_hidden,
            out_dim=self.num_clusters,
        ).to(self.device)

    def _encode_batch(
        self, batch_views: Sequence[torch.Tensor]
    ) -> tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        projections: List[torch.Tensor] = []
        reconstructions: List[torch.Tensor] = []
        originals: List[torch.Tensor] = []
        latents: List[torch.Tensor] = []
        for view, autoencoder in zip(batch_views, self.autoencoders):
            projected, latent, _, _, reconstruction_raw, original_raw = autoencoder(view)
            projections.append(self.shared_mapper(projected))
            latents.append(latent)
            reconstructions.append(reconstruction_raw)
            originals.append(original_raw)
        return projections, latents, reconstructions, originals

    def _fuse_embeddings(self, projections: List[torch.Tensor]) -> torch.Tensor:
        fused, _ = self.view_attention(projections)
        return fused

    def _structure_embedding(self, fused: torch.Tensor) -> torch.Tensor:
        if self.structure_mlp is None:
            return fused
        return self.structure_mlp(fused)

    def _collect_full_embeddings(self, tensor_views: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        dataset = TensorDataset(*tensor_views)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.schedule.batch_size or len(dataset),
            shuffle=False,
        )
        was_training = self.autoencoders.training
        self.autoencoders.eval()
        self.shared_mapper.eval()
        self.view_attention.eval()
        if self.structure_mlp is not None:
            self.structure_mlp.eval()

        collected: Optional[List[List[torch.Tensor]]] = None
        with torch.no_grad():
            for batch in loader:
                batch_views = [view.to(self.device) for view in batch]
                projections, _, _, _ = self._encode_batch(batch_views)
                if collected is None:
                    collected = [[] for _ in projections]
                for idx, projection in enumerate(projections):
                    collected[idx].append(projection.detach())

        if was_training:
            self.autoencoders.train()
            self.shared_mapper.train()
            self.view_attention.train()
            if self.structure_mlp is not None:
                self.structure_mlp.train()

        if collected is None:
            return []
        return [torch.cat(parts, dim=0) for parts in collected]

    def _prepare_cluster_centers(self, tensor_views: Sequence[torch.Tensor]) -> None:
        if self.num_clusters is None:
            return
        with torch.no_grad():
            projections = self._collect_full_embeddings(tensor_views)
            fused = self._fuse_embeddings(projections)
            structure = F.normalize(self._structure_embedding(fused), dim=1)
            features = structure.detach().cpu().numpy()

        centers_np = None
        if _SKKMeans is not None:
            try:
                kmeans = _SKKMeans(
                    n_clusters=self.num_clusters,
                    init="k-means++",
                    n_init=self.cfg.kmeans_n_init,
                    random_state=0,
                )
                kmeans.fit(features)
                centers_np = kmeans.cluster_centers_
            except Exception:
                centers_np = None
        if centers_np is None:
            _, centers_np = simple_kmeans(features, self.num_clusters)

        new_centers = torch.tensor(centers_np, device=self.device, dtype=torch.float32)
        ema = float(self.cfg.center_ema_alpha)
        if self.cluster_centers_raw is None or ema <= 0.0:
            self.cluster_centers_raw = new_centers
        else:
            self.cluster_centers_raw = ema * self.cluster_centers_raw + (1.0 - ema) * new_centers

    def _dec_assign(self, structure: torch.Tensor, epoch: int) -> Optional[torch.Tensor]:
        if self.cluster_centers_raw is None:
            return None
        progress = epoch / max(self.total_epochs - 1, 1)
        tau = self.cfg.dec_tau_start + (self.cfg.dec_tau_end - self.cfg.dec_tau_start) * progress
        return soft_assign_dec(
            structure,
            self.cluster_centers_raw,
            tau=max(float(tau), 1e-6),
            normalize=True,
        )

    def _final_predictions(self, tensor_views: Sequence[torch.Tensor]) -> np.ndarray:
        projections = self._collect_full_embeddings(tensor_views)
        with torch.no_grad():
            fused, view_weights = self.view_attention(projections)
            structure = self._structure_embedding(fused)
            q = self._dec_assign(structure, self.total_epochs - 1)
            semantic_views = _semantic_assignments(projections, self.cluster_head)
            if q is not None and semantic_views is not None:
                semantic = _aggregate_semantic_assignments(semantic_views, view_weights)
                assert semantic is not None
                alpha = min(max(float(self.cfg.alpha_fusion), 0.0), 1.0)
                assignment = alpha * q + (1.0 - alpha) * semantic
                return assignment.argmax(dim=1).detach().cpu().numpy()
            if q is not None:
                return q.argmax(dim=1).detach().cpu().numpy()

            features = F.normalize(structure, dim=1).detach().cpu().numpy()
            labels, _ = simple_kmeans(features, self.num_clusters or 2)
            return labels

    def fit(
        self,
        multiview_data: Sequence[np.ndarray],
        labels: Optional[Sequence[int]] = None,
        eval_interval: int = 10,
    ) -> Dict[str, float]:
        tensor_views = [torch.from_numpy(view).float() for view in multiview_data]
        dataset = TensorDataset(*tensor_views)

        if labels is not None:
            self.num_clusters = len(np.unique(labels))
        if self.num_clusters is None:
            raise ValueError("The demo requires the number of clusters; pass labels or set num_clusters.")
        self._ensure_cluster_head()
        self._configure_training()
        assert self.optimizer is not None
        assert self.scheduler is not None

        stage_plan = ["pretrain"] * max(self.cfg.schedule.pretrain_epochs, 0)
        stage_plan += ["joint"] * max(self.cfg.schedule.joint_epochs + self.cfg.schedule.cluster_epochs, 0)
        if not stage_plan:
            stage_plan = ["joint"]
        stage_counters = {"pretrain": 0, "joint": 0}

        loader_kwargs = {
            "batch_size": self.cfg.schedule.batch_size or len(dataset),
            "shuffle": True,
            "drop_last": False,
            "num_workers": self.cfg.dataloader_num_workers,
            "pin_memory": self.cfg.dataloader_pin_memory,
        }
        if self.cfg.dataloader_num_workers > 0:
            loader_kwargs["persistent_workers"] = self.cfg.dataloader_persistent_workers
            loader_kwargs["prefetch_factor"] = self.cfg.dataloader_prefetch_factor

        history: List[Dict[str, float]] = []
        for epoch, stage in enumerate(stage_plan):
            local_epoch = stage_counters[stage]
            stage_counters[stage] += 1

            if stage == "joint":
                refresh = self.cfg.schedule.center_refresh_interval or 20
                if (
                    self.cluster_centers_raw is None
                    or local_epoch == 0
                    or (refresh > 0 and local_epoch % refresh == 0)
                ):
                    self._prepare_cluster_centers(tensor_views)
                    self._last_center_update_epoch = epoch

            progress = epoch / max(len(stage_plan) - 1, 1)
            temperature = self.cfg.schedule.temperature_min + (
                self.cfg.schedule.temperature_max - self.cfg.schedule.temperature_min
            ) * progress
            dataloader = DataLoader(dataset, **loader_kwargs)
            epoch_metrics: List[Dict[str, float]] = []

            self.autoencoders.train()
            self.shared_mapper.train()
            self.view_attention.train()
            if self.structure_mlp is not None:
                self.structure_mlp.train()
            if self.cluster_head is not None:
                self.cluster_head.train()

            for batch in dataloader:
                batch_views = [view.to(self.device) for view in batch]
                projections, _, reconstructions, originals = self._encode_batch(batch_views)
                fused, view_weights = self.view_attention(projections)
                structure = self._structure_embedding(fused)
                recon_loss = torch.stack(
                    [F.mse_loss(recon, original) for recon, original in zip(reconstructions, originals)]
                ).mean()

                if stage == "pretrain":
                    lambda_recon = (
                        self.cfg.lambda_recon
                        if self.cfg.lambda_recon_pretrain is None
                        else self.cfg.lambda_recon_pretrain
                    )
                    loss = lambda_recon * recon_loss
                    loss_dict = {
                        "loss_total": loss,
                        "loss_recon": recon_loss.detach(),
                        "loss_inst": torch.tensor(0.0, device=self.device),
                        "loss_view": torch.tensor(0.0, device=self.device),
                        "loss_cluster": torch.tensor(0.0, device=self.device),
                    }
                else:
                    current_weights = self.loss_scheduler.get_weights(stage, local_epoch)
                    current_weights["lambda_var"] = self.cfg.variance_beta
                    current_weights["cluster_dec_scale"] = self.cfg.cluster_dec_scale
                    current_weights["dec_alpha"] = self.cfg.dec_alpha
                    current_weights["lambda_ccl"] = self.cfg.lambda_ccl
                    current_weights["tau_cluster"] = self.cfg.tau_cluster
                    current_weights["lambda_proto_ccl"] = self.cfg.lambda_proto_ccl
                    current_weights["tau_proto_ccl"] = self.cfg.tau_proto_ccl

                    q_struct = self._dec_assign(structure, epoch)
                    semantic_views = _semantic_assignments(projections, self.cluster_head)
                    semantic = _aggregate_semantic_assignments(semantic_views, view_weights)
                    loss_inputs = projections + [fused] if self.cfg.loss_use_fused else projections
                    loss_dict = compute_total_loss(
                        loss_inputs,
                        q=q_struct,
                        q_views=semantic_views,
                        loss_weights=current_weights,
                        temperature=temperature,
                        q_dec=q_struct,
                        s=semantic,
                    )
                    recon_weight = max(0.5, 1.0 - 0.5 * min(progress, 0.8))
                    loss = loss_dict["loss_total"] + recon_weight * recon_loss
                    loss_dict["loss_total"] = loss
                    loss_dict["loss_recon"] = recon_loss.detach()

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    itertools.chain(
                        self.autoencoders.parameters(),
                        self.shared_mapper.parameters(),
                        self.view_attention.parameters(),
                    ),
                    max_norm=5.0,
                )
                self.optimizer.step()

                epoch_metrics.append(
                    {
                        key: float(value.detach()) if torch.is_tensor(value) else float(value)
                        for key, value in loss_dict.items()
                    }
                )

            averaged: Dict[str, float] = {}
            for key in epoch_metrics[0]:
                averaged[key] = float(np.mean([metric[key] for metric in epoch_metrics]))
            history.append(averaged)
            if eval_interval > 0 and (epoch + 1) % eval_interval == 0:
                print(f"Epoch {epoch + 1}/{len(stage_plan)} [{stage}]: {averaged}")
            self.scheduler.step()

        if self.cluster_centers_raw is None:
            self._prepare_cluster_centers(tensor_views)

        results = history[-1] if history else {}
        if labels is not None:
            predictions = self._final_predictions(tensor_views)
            results.update(
                {
                    "ACC": float(clustering_accuracy(labels, predictions)),
                    "NMI": float(normalized_mutual_info(labels, predictions)),
                    "Purity": float(purity_score(labels, predictions)),
                    "ARI": float(adjusted_rand_index(labels, predictions)),
                }
            )
        return results
