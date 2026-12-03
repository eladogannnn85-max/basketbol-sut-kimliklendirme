"""Sadeleştirilmiş ST-GCN benzeri iskelet encoder ve batch-hard triplet loss."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from shot_id.features.angles import EDGES, JOINTS

NUM_JOINTS = len(JOINTS)


def build_adjacency(num_joints: int = NUM_JOINTS) -> torch.Tensor:
    """Kendi kendine bağlantılı, simetrik normalize komşuluk matrisi (V, V)."""
    if num_joints < 1:
        raise ValueError("num_joints pozitif olmalıdır.")
    adj = np.eye(num_joints, dtype=np.float32)
    for i, j in EDGES:
        if i < num_joints and j < num_joints:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    deg = adj.sum(axis=1)
    norm = adj / np.sqrt(deg[:, None] * deg[None, :])
    return torch.tensor(norm, dtype=torch.float32)


class STBlock(nn.Module):
    """Uzamsal (eklemler arası) + zamansal (kareler arası) evrişim bloğu."""

    def __init__(self, in_channels: int, out_channels: int, adj: torch.Tensor, stride: int = 1) -> None:
        super().__init__()
        self.register_buffer("A", adj)
        self.spatial = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                stride=(stride, 1),
                padding=(4, 0),
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.res: nn.Module = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.einsum("bctv,vw->bctw", x, self.A)
        y = self.temporal(self.spatial(y))
        return F.relu(y + self.res(x))


class SkeletonEncoder(nn.Module):
    """(B, 3, T, V) iskelet dizisini L2-normalize edilmiş (B, emb_dim) imzaya çevirir."""

    def __init__(self, in_channels: int = 3, embedding_dim: int = 64) -> None:
        super().__init__()
        self.in_channels = in_channels
        adj = build_adjacency(NUM_JOINTS)
        self.bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        self.blocks = nn.Sequential(
            STBlock(in_channels, 32, adj),
            STBlock(32, 64, adj, stride=2),
            STBlock(64, 64, adj, stride=2),
        )
        self.fc = nn.Linear(64, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels or x.shape[3] != NUM_JOINTS:
            raise ValueError(
                f"(B, {self.in_channels}, T, {NUM_JOINTS}) bekleniyor, gelen: {tuple(x.shape)}"
            )
        bsz, ch, t_len, v_len = x.shape
        if self.training and bsz < 2:
            raise ValueError("BatchNorm eğitim modunda batch_size >= 2 olmalıdır.")

        x = self.bn(x.permute(0, 1, 3, 2).reshape(bsz, ch * v_len, t_len))
        x = x.reshape(bsz, ch, v_len, t_len).permute(0, 1, 3, 2)
        x = self.blocks(x).mean(dim=(2, 3))
        return F.normalize(self.fc(x), dim=1)


def batch_hard_triplet(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """Her örnek için en uzak pozitifi ve en yakın negatifi seçen sayısal-kararlı triplet loss."""
    # L2-normalize embedding'ler için sqrt(0) gradyan patlamasını önleyen güvenli Öklid mesafesi
    sq_dists = (torch.cdist(embeddings, embeddings) ** 2).clamp_min(1e-12)
    dists = torch.sqrt(sq_dists)

    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    pos_mask = same & ~eye
    neg_mask = ~same
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)

    if int(valid.sum()) == 0:
        return embeddings.sum() * 0.0

    neg_inf = torch.tensor(-1.0, dtype=dists.dtype, device=dists.device)
    pos_inf = torch.tensor(float("inf"), dtype=dists.dtype, device=dists.device)
    hardest_pos = torch.where(pos_mask, dists, neg_inf).max(dim=1).values
    hardest_neg = torch.where(neg_mask, dists, pos_inf).min(dim=1).values

    losses = F.relu(hardest_pos - hardest_neg + margin)
    return losses[valid].mean()
