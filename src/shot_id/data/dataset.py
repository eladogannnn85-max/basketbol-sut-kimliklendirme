"""PyTorch Dataset ve metric learning (P x K) batch örnekleyici."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from shot_id.data.augment import random_view


class ShotSkeletonDataset(Dataset):
    """(N, T, V, 3) normalize iskelet dizilerini (3, T, V) tensörlerine çevirir."""

    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        max_deg: float = 60.0,
        seed: int = 0,
    ) -> None:
        if sequences.ndim != 4 or sequences.shape[-1] != 3:
            raise ValueError(f"(N, T, V, 3) bekleniyor, gelen: {sequences.shape}")
        if len(sequences) != len(labels):
            raise ValueError("sequences ve labels uzunlukları eşit olmalıdır.")
        self.sequences = sequences.astype(np.float32, copy=False)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment
        self.max_deg = max_deg
        self.base_seed = seed
        self._worker_rngs: dict[int, np.random.Generator] = {}

    def _get_rng(self) -> np.random.Generator:
        info = get_worker_info()
        worker_id = info.id if info is not None else -1
        if worker_id not in self._worker_rngs:
            seed = self.base_seed + (worker_id + 1) * 1009
            self._worker_rngs[worker_id] = np.random.default_rng(seed)
        return self._worker_rngs[worker_id]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        if self.augment:
            seq = random_view(seq, max_deg=self.max_deg, rng=self._get_rng())
        tensor = torch.from_numpy(np.ascontiguousarray(seq)).permute(2, 0, 1).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


def sample_pk_batch(
    sequences: np.ndarray,
    labels: np.ndarray,
    p_players: int = 8,
    k_clips: int = 4,
    rng: np.random.Generator | None = None,
    max_deg: float = 60.0,
    augment: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """P oyuncu x K klip seçer; istenirse her klibe rastgele Y-ekseni döndürmesi uygular."""
    if p_players < 2 or k_clips < 2:
        raise ValueError("Triplet learning için p_players >= 2 ve k_clips >= 2 olmalıdır.")

    generator = rng or np.random.default_rng()
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        raise ValueError("Triplet batch için en az 2 farklı oyuncu kimliği gereklidir.")

    chosen_players = generator.choice(
        unique_labels,
        size=min(p_players, len(unique_labels)),
        replace=False,
    )
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for lab in chosen_players:
        pool = np.where(labels == lab)[0]
        picked = generator.choice(pool, size=k_clips, replace=len(pool) < k_clips)
        for idx in picked:
            seq = sequences[idx]
            if augment:
                seq = random_view(seq, max_deg=max_deg, rng=generator)
            xs.append(seq)
            ys.append(int(lab))

    batch_x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float()
    batch_y = torch.tensor(ys, dtype=torch.long)
    return batch_x, batch_y
