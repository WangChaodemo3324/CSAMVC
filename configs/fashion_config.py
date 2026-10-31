"""Fashion settings transferred to the public CSAMVC framework.

The original dataset builder lives in the full research codebase. This file
contains the settings supported by the public framework, with manuscript
contrastive and DEC temperatures fixed at 0.5.
"""

from config import EncoderConfig, FrameworkConfig, LossSchedulerConfig, TrainingSchedule


def build_fashion_config() -> FrameworkConfig:
    view_dims = (784, 784, 784)
    encoder_cfgs = [
        EncoderConfig(
            input_dim=784,
            hidden_dims=(1024, 512, 256),
            output_dim=256,
            dropout=0.22,
            projector_hidden=384,
            projector_output=256,
            projector_dropout=0.25,
            input_noise_std=0.06,
        ),
        EncoderConfig(
            input_dim=784,
            hidden_dims=(896, 448, 224),
            output_dim=256,
            dropout=0.20,
            projector_hidden=352,
            projector_output=256,
            projector_dropout=0.22,
            input_noise_std=0.06,
        ),
        EncoderConfig(
            input_dim=784,
            hidden_dims=(768, 384, 192),
            output_dim=256,
            dropout=0.18,
            projector_hidden=320,
            projector_output=256,
            projector_dropout=0.20,
            input_noise_std=0.06,
        ),
    ]
    schedule = TrainingSchedule(
        epochs=420,
        pretrain_epochs=150,
        joint_epochs=270,
        cluster_epochs=0,
        batch_size=192,
        temperature_min=0.5,
        temperature_max=0.5,
        center_refresh_interval=20,
    )
    loss_schedule = LossSchedulerConfig(
        inst_warmup_epochs=50,
        inst_min_weight=0.18,
        cluster_inst_scale=0.58,
        joint_topk=8,
        cluster_topk=14,
        view_joint_scale=1.0,
        view_cluster_scale=1.1,
        global_joint_scale=1.0,
        global_cluster_scale=0.85,
        joint_cluster_warmup_epochs=18,
    )
    return FrameworkConfig(
        view_dims=view_dims,
        encoder_cfgs=encoder_cfgs,
        embed_dim=256,
        schedule=schedule,
        lambda_recon=1.0,
        lambda_inst=0.85,
        lambda_view=0.3,
        lambda_cluster=0.5,
        lambda_cross=0.16,
        lambda_align=0.38,
        variance_beta=3e-3,
        lambda_global=0.33,
        topk_pos=12,
        loss_schedule=loss_schedule,
        cluster_dec_scale=0.2,
        cluster_stage_inst_scale=0.8,
        cluster_stage_cluster_scale=1.55,
        center_ema_alpha=0.0,
        kmeans_n_init=50,
        dec_tau_start=0.5,
        dec_tau_end=0.5,
        dec_alpha=0.5,
        lambda_ccl=0.05,
        tau_cluster=0.5,
        lambda_proto_ccl=0.02,
        tau_proto_ccl=0.5,
        final_inst_weight=1.0,
        use_structure_mlp=True,
        struct_mlp_hidden=256,
        struct_mlp_out=256,
        cluster_mlp_hidden=128,
        alpha_fusion=0.5,
        loss_use_fused=True,
    )
