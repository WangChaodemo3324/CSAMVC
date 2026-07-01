from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass
class EncoderConfig:
    """Per-view MLP encoder and projector configuration."""

    input_dim: int
    hidden_dims: Sequence[int]
    output_dim: int
    dropout: float = 0.0
    projector_hidden: int = 0
    projector_output: int = 0
    projector_dropout: float = 0.0
    input_noise_std: float = 0.1


@dataclass
class TrainingSchedule:
    """Training schedule used by the demo."""

    epochs: int = 0
    pretrain_epochs: int = 0
    joint_epochs: int = 0
    cluster_epochs: int = 0
    batch_size: int = 128
    temperature_min: float = 0.2
    temperature_max: float = 0.7
    center_refresh_interval: Optional[int] = None


@dataclass
class LossSchedulerConfig:
    """Lightweight loss scheduling knobs."""

    inst_warmup_epochs: int = 0
    inst_min_weight: float = 0.0
    cluster_inst_scale: float = 1.0
    joint_topk: int = 0
    cluster_topk: int = 0
    view_joint_scale: float = 1.0
    view_cluster_scale: float = 1.0
    global_joint_scale: float = 1.0
    global_cluster_scale: float = 1.0
    joint_cluster_warmup_epochs: int = 0


@dataclass
class FrameworkConfig:
    """CSAMVC demo configuration."""

    view_dims: Sequence[int]
    encoder_cfgs: Sequence[EncoderConfig]
    embed_dim: int
    schedule: TrainingSchedule

    lambda_recon: float = 1.0
    lambda_inst: float = 1.0
    lambda_view: float = 0.5
    lambda_cluster: float = 1.0
    lambda_cross: float = 0.0
    lambda_align: float = 0.05
    variance_beta: float = 1e-4
    lambda_global: float = 0.0

    lambda_recon_pretrain: Optional[float] = None
    lambda_view_pretrain: Optional[float] = None
    lambda_inst_pretrain: Optional[float] = None
    pretrain_inst_weight: float = 0.0

    topk_pos: int = 5
    loss_schedule: Optional[LossSchedulerConfig] = None
    cluster_logit_temp: float = 0.25
    cluster_dec_scale: float = 0.1
    cluster_stage_inst_scale: float = 1.0
    cluster_stage_cluster_scale: float = 1.0

    center_ema_alpha: float = 0.0
    kmeans_n_init: int = 10
    dec_tau_start: float = 1.6
    dec_tau_end: float = 0.6
    dec_alpha: float = 0.5

    lambda_ccl: float = 0.05
    tau_cluster: float = 0.5
    lambda_proto_ccl: float = 0.0
    tau_proto_ccl: float = 0.5
    final_inst_weight: float = 0.1

    use_structure_mlp: bool = True
    struct_mlp_hidden: int = 256
    struct_mlp_out: int = 128
    cluster_mlp_hidden: int = 128

    alpha_fusion: float = 0.5
    loss_use_fused: bool = True

    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False
    dataloader_persistent_workers: bool = False
    dataloader_prefetch_factor: int = 2
