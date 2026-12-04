"""ST-GCN iskelet encoder eğitim ve embedding çıkarma boru hattı."""

from __future__ import annotations

import numpy as np
import torch

from shot_id.config import ProjectConfig
from shot_id.data.augment import canonical_align_y
from shot_id.data.dataset import sample_pk_batch
from shot_id.models.stgcn import SkeletonEncoder, batch_hard_triplet


def train_encoder(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: ProjectConfig | None = None,
) -> tuple[SkeletonEncoder, list[float]]:
    """Yalnızca EĞİTİM oturumları üzerinde SkeletonEncoder eğitir.

    Parametreler:
        x_train: (N, T, 13, 3) normalize iskelet dizileri.
        y_train: (N,) tamsayı oyuncu kimlikleri.
    """
    cfg = cfg or ProjectConfig()
    cfg.validate()

    prepared = (
        np.stack([canonical_align_y(seq) for seq in x_train])
        if cfg.augmentation.use_canonical_alignment
        else x_train
    )

    device = cfg.training.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.training.seed)
        model = SkeletonEncoder(in_channels=3, embedding_dim=cfg.model.embedding_dim)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    rng = np.random.default_rng(cfg.training.seed)
    losses: list[float] = []

    for _epoch in range(cfg.training.epochs):
        model.train()
        total_loss = 0.0
        for _step in range(cfg.training.steps_per_epoch):
            xb, yb = sample_pk_batch(
                prepared,
                y_train,
                p_players=cfg.training.players_per_batch,
                k_clips=cfg.training.clips_per_player,
                rng=rng,
                max_deg=cfg.augmentation.max_rotation_deg,
                augment=cfg.augmentation.use_random_y_rotation,
            )
            emb = model(xb.to(device))
            loss = batch_hard_triplet(emb, yb.to(device), margin=cfg.model.triplet_margin)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        losses.append(total_loss / max(cfg.training.steps_per_epoch, 1))

    return model, losses


@torch.no_grad()
def embed_sequences(
    model: SkeletonEncoder,
    sequences: np.ndarray,
    device: str = "cpu",
    batch_size: int = 64,
    canonical_align: bool = False,
) -> np.ndarray:
    """Değerlendirme/arama klipleri için random augmentation olmadan embedding üretir."""
    model.eval()
    seq_in = (
        np.stack([canonical_align_y(seq) for seq in sequences])
        if canonical_align and len(sequences) > 0
        else sequences
    )
    outputs: list[np.ndarray] = []
    for start in range(0, len(seq_in), batch_size):
        chunk = seq_in[start : start + batch_size]
        tensor = torch.from_numpy(np.ascontiguousarray(chunk)).permute(0, 3, 1, 2).float().to(device)
        outputs.append(model(tensor).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 0), dtype=np.float32)
