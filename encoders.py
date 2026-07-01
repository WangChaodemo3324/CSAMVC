from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import EncoderConfig


def _build_backbone(dims: Sequence[int], dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    num_layers = len(dims) - 1
    for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(in_dim, out_dim))
        if idx < num_layers - 1:
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


def _build_projection(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def _build_decoder(dims: Sequence[int], dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    num_layers = len(dims) - 1
    for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(in_dim, out_dim))
        if idx < num_layers - 1:
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ViewAutoencoder(nn.Module):
    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        backbone_dims = [cfg.input_dim, *cfg.hidden_dims, cfg.output_dim]
        decoder_dims = [cfg.output_dim, *list(cfg.hidden_dims[::-1]), cfg.input_dim]

        self.backbone = _build_backbone(backbone_dims, cfg.dropout)
        self.projection = _build_projection(
            cfg.output_dim,
            cfg.projector_hidden,
            cfg.projector_output,
            cfg.projector_dropout,
        )
        self.decoder = _build_decoder(decoder_dims, cfg.dropout)
        self.input_noise_std = float(cfg.input_noise_std)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def project(self, latent: torch.Tensor) -> torch.Tensor:
        return self.projection(latent)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        noisy = x + self.input_noise_std * torch.randn_like(x) if self.input_noise_std > 0.0 else x
        latent = self.encode(noisy)
        projected = self.project(latent)
        reconstruction = self.decode(latent)
        return (
            projected,
            latent,
            F.normalize(reconstruction, dim=1),
            F.normalize(x, dim=1),
            reconstruction,
            x,
        )


class SharedSemanticMapper(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mapper = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mapper(z)


class ClusterMLP(nn.Module):
    """Semantic clustering prediction head."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StructureMLP(nn.Module):
    """Map fused semantic representation into a structure-aware space."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_view_encoder(cfg: EncoderConfig) -> nn.Module:
    return ViewAutoencoder(cfg)
