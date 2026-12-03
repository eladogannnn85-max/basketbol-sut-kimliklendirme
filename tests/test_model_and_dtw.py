"""ST-GCN modeli, triplet loss sayısal kararlılığı ve DTW baseline testleri."""

import numpy as np
import pytest
import torch

from shot_id.eval.dtw_baseline import (
    distance_matrix,
    dtw_distance,
    pairwise_dtw_distance,
)
from shot_id.models.stgcn import SkeletonEncoder, batch_hard_triplet


def test_stgcn_forward_l2_normalized_and_guards_batch_size():
    model = SkeletonEncoder(in_channels=3, embedding_dim=64)
    x = torch.randn(4, 3, 64, 13)
    emb = model(x)
    assert emb.shape == (4, 64)
    norms = torch.linalg.norm(emb, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)

    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 64, 13))


def test_batch_hard_triplet_finite_even_with_identical_embeddings():
    base = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    emb = base.clone().detach().requires_grad_(True)
    labels = torch.tensor([0, 0, 1, 1])
    loss = batch_hard_triplet(emb, labels, margin=0.3)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(emb.grad).all()

    zero_loss = batch_hard_triplet(emb.detach(), torch.tensor([0, 0, 0, 0]), margin=0.3)
    assert float(zero_loss.item()) == 0.0


def test_dtw_distance_and_pairwise():
    s1 = np.ones((16, 3), dtype=np.float32)
    s2 = np.ones((20, 3), dtype=np.float32) * 2.0
    assert dtw_distance(s1, s1) == 0.0
    mat = distance_matrix([s1, s2])
    assert mat.shape == (2, 2)
    assert mat[0, 1] == mat[1, 0] > 0.0

    pg = pairwise_dtw_distance([s1], [s1, s2])
    assert pg.shape == (1, 2)
    assert pg[0, 0] == 0.0 and pg[0, 1] > 0.0
