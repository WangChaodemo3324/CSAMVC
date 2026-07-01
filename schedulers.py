from __future__ import annotations

from dataclasses import asdict
from typing import Dict

from config import FrameworkConfig, LossSchedulerConfig


class LossWeightScheduler:
    def __init__(self, cfg: FrameworkConfig, base_weights: Dict[str, float]) -> None:
        self.cfg = cfg
        if cfg.loss_schedule is None:
            self.schedule_cfg = LossSchedulerConfig(
                inst_warmup_epochs=0,
                inst_min_weight=base_weights.get("lambda_inst", 0.0),
                cluster_inst_scale=1.0,
                joint_topk=int(base_weights.get("topk_pos", 5)),
                cluster_topk=int(base_weights.get("topk_pos", 5)),
                view_joint_scale=1.0,
                view_cluster_scale=1.0,
                global_joint_scale=1.0,
                global_cluster_scale=1.0,
                joint_cluster_warmup_epochs=0,
            )
        else:
            self.schedule_cfg: LossSchedulerConfig = cfg.loss_schedule
        self.base = base_weights

    def _copy_base(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self.base.items()}

    def get_weights(self, stage: str, stage_epoch: int) -> Dict[str, float]:
        weights = self._copy_base()
        # Default keep configured topk for pre-stage
        weights["topk_pos"] = getattr(self.cfg, "topk_pos", weights.get("topk_pos", 5))
        align_base = self.base.get("lambda_align", 0.0)
        joint_epochs = max(0, self.cfg.schedule.joint_epochs)
        cluster_epochs = max(0, self.cfg.schedule.cluster_epochs)
        total_span = max(1, joint_epochs + cluster_epochs)

        if stage == "pretrain":
            for key in ("lambda_inst", "lambda_view", "lambda_cluster", "lambda_global", "lambda_cross", "lambda_align"):
                weights[key] = 0.0
            return weights

        if stage == "joint":
            warmup = max(1, self.schedule_cfg.inst_warmup_epochs)
            progress = min(1.0, stage_epoch / warmup)
            min_inst = max(0.0, self.schedule_cfg.inst_min_weight)
            base_inst = self.base.get("lambda_inst", 0.0)
            weights["lambda_inst"] = min_inst + (base_inst - min_inst) * progress
            weights["lambda_view"] = self.base.get("lambda_view", 0.0) * self.schedule_cfg.view_joint_scale
            weights["lambda_global"] = self.base.get("lambda_global", 0.0) * self.schedule_cfg.global_joint_scale
            cluster_base = self.base.get("lambda_cluster", 0.0)
            cluster_warmup = getattr(self.schedule_cfg, "joint_cluster_warmup_epochs", 60)
            cluster_progress = min(1.0, stage_epoch / max(1, cluster_warmup))
            weights["lambda_cluster"] = cluster_base * cluster_progress
            weights["topk_pos"] = self.schedule_cfg.joint_topk
            if joint_epochs > 0:
                progress_align = min(1.0, max(0.0, stage_epoch / joint_epochs))
            else:
                progress_align = 0.0
            weights["lambda_align"] = align_base * (0.3 + 0.7 * progress_align)
            return weights

        if stage == "cluster":
            weights["lambda_inst"] = self.base.get("lambda_inst", 0.0) * self.schedule_cfg.cluster_inst_scale
            weights["lambda_view"] = self.base.get("lambda_view", 0.0) * self.schedule_cfg.view_cluster_scale
            weights["lambda_global"] = self.base.get("lambda_global", 0.0) * self.schedule_cfg.global_cluster_scale
            weights["topk_pos"] = self.schedule_cfg.cluster_topk
            weights["lambda_align"] = align_base
            return weights

        return weights

    def state_dict(self) -> Dict[str, float]:
        return {"base": self.base.copy(), "schedule": asdict(self.schedule_cfg) if self.schedule_cfg is not None else {}}
