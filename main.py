import argparse
import os
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")

from config import EncoderConfig, FrameworkConfig, LossSchedulerConfig, TrainingSchedule
from data import generate_synthetic_multiview_data
from framework import MultiViewClusteringFramework
from preprocess import set_seed


def parse_view_dims(value: str) -> tuple[int, ...]:
    try:
        dims = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("view dimensions must be comma-separated integers") from exc
    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError("view dimensions must be positive integers")
    return dims


def hidden_dims(input_dim: int, embed_dim: int) -> tuple[int, ...]:
    if input_dim <= 128:
        return (max(128, embed_dim * 2), max(64, embed_dim))
    if input_dim <= 512:
        return (512, 256, max(128, embed_dim))
    return (1024, 512, max(256, embed_dim))


def build_demo_framework(
    view_dims: Sequence[int],
    *,
    embed_dim: int,
    batch_size: int,
    pretrain_epochs: int,
    joint_epochs: int,
    cluster_epochs: int,
) -> MultiViewClusteringFramework:
    encoder_cfgs = [
        EncoderConfig(
            input_dim=dim,
            hidden_dims=hidden_dims(dim, embed_dim),
            output_dim=embed_dim,
            dropout=0.1,
            projector_hidden=max(128, embed_dim * 2),
            projector_output=embed_dim,
            projector_dropout=0.1,
            input_noise_std=0.05,
        )
        for dim in view_dims
    ]

    schedule = TrainingSchedule(
        pretrain_epochs=pretrain_epochs,
        joint_epochs=joint_epochs,
        cluster_epochs=cluster_epochs,
        batch_size=batch_size,
        temperature_min=0.2,
        temperature_max=0.7,
        center_refresh_interval=max(1, cluster_epochs // 2) if cluster_epochs > 0 else 5,
    )
    loss_schedule = LossSchedulerConfig(
        inst_warmup_epochs=max(1, pretrain_epochs // 2),
        inst_min_weight=0.2,
        joint_topk=5,
        cluster_topk=3,
        joint_cluster_warmup_epochs=max(1, joint_epochs // 3),
    )
    cfg = FrameworkConfig(
        view_dims=view_dims,
        encoder_cfgs=encoder_cfgs,
        embed_dim=embed_dim,
        schedule=schedule,
        lambda_recon=1.0,
        lambda_inst=1.0,
        lambda_view=0.5,
        lambda_cluster=1.0,
        lambda_align=0.05,
        variance_beta=1e-4,
        lambda_recon_pretrain=1.0,
        lambda_view_pretrain=0.0,
        lambda_inst_pretrain=0.0,
        loss_schedule=loss_schedule,
        kmeans_n_init=10,
        dec_alpha=0.5,
        tau_cluster=0.5,
        lambda_ccl=0.05,
        lambda_proto_ccl=0.0,
        use_structure_mlp=True,
        struct_mlp_hidden=max(128, embed_dim * 2),
        struct_mlp_out=embed_dim,
        alpha_fusion=0.5,
        center_ema_alpha=0.9,
        final_inst_weight=0.1,
    )
    return MultiViewClusteringFramework(cfg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal CSAMVC demo on synthetic multi-view data."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--view-dims", type=parse_view_dims, default=(64, 96, 128))
    parser.add_argument("--cluster-std", type=float, default=0.6)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--joint-epochs", type=int, default=10)
    parser.add_argument("--cluster-epochs", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    views, labels = generate_synthetic_multiview_data(
        n_samples=args.samples,
        view_dims=args.view_dims,
        num_clusters=args.clusters,
        cluster_std=args.cluster_std,
        random_state=args.seed,
    )
    model = build_demo_framework(
        [view.shape[1] for view in views],
        embed_dim=args.embed_dim,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        joint_epochs=args.joint_epochs,
        cluster_epochs=args.cluster_epochs,
    )

    print("CSAMVC demo: synthetic multi-view data only.")
    print(
        f"samples={args.samples}, clusters={args.clusters}, "
        f"views={list(args.view_dims)}, seed={args.seed}"
    )
    results = model.fit(views, labels=labels, eval_interval=args.eval_interval)

    metric_names = ("ACC", "NMI", "Purity", "ARI")
    summary = {name: results[name] for name in metric_names if name in results}
    print("Final metrics:", {key: round(float(value), 4) for key, value in summary.items()})


if __name__ == "__main__":
    main()
