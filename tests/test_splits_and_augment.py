"""Oturum bazlı bölme, shot_id sızıntısı, kanonik hizalama ve Y-döndürme testleri."""

import numpy as np
import pytest

from shot_id.config import AugmentationConfig, load_config
from shot_id.data.augment import canonical_align_y, random_view, rotate_y
from shot_id.data.splits import (
    DataLeakageError,
    effective_shot_keys,
    effective_session_keys,
    make_session_splits,
    validate_no_session_leakage,
)


def test_session_splits_handles_shared_session_labels_across_players():
    players = ["P01", "P01", "P02", "P02"]
    sessions = ["S1", "S2", "S1", "S2"]
    train_idx, test_idx = make_session_splits(players, sessions, test_ratio=0.5, seed=7)
    eff = effective_session_keys(players, sessions)
    assert len({eff[i] for i in train_idx} & {eff[i] for i in test_idx}) == 0
    assert len(train_idx) == 2 and len(test_idx) == 2


def test_session_splits_scopes_reused_shot_numbers_by_player():
    players = ["P01", "P01", "P02", "P02"]
    sessions = ["S1", "S2", "S1", "S2"]
    shots = ["shot_1", "shot_2", "shot_1", "shot_2"]
    train_idx, test_idx = make_session_splits(
        players, sessions, shot_ids=shots, test_ratio=0.5, seed=7
    )
    scoped = effective_shot_keys(players, shots)
    assert len({scoped[i] for i in train_idx} & {scoped[i] for i in test_idx}) == 0


def test_effective_shot_keys_checks_lengths():
    with pytest.raises(ValueError):
        effective_shot_keys(["P01"], [])


def test_validate_no_session_leakage_detects_session_and_shot_overlap():
    with pytest.raises(DataLeakageError):
        validate_no_session_leakage(["P01::S1"], ["P01::S1"])

    with pytest.raises(DataLeakageError):
        validate_no_session_leakage(
            ["P01::S1"],
            ["P01::S2"],
            train_shot_ids=["SHOT_01"],
            test_shot_ids=["SHOT_01"],
        )


def test_rotate_y_and_canonical_align_y():
    pts = np.zeros((8, 13, 3), dtype=np.float32)
    pts[:, 7, :] = [-0.2, 0.0, 0.2]
    pts[:, 8, :] = [0.2, 0.0, -0.2]
    rot = rotate_y(pts, 90.0)
    assert np.allclose(rot[..., 1], pts[..., 1], atol=1e-5)
    assert np.allclose(np.linalg.norm(rot, axis=-1), np.linalg.norm(pts, axis=-1), atol=1e-5)

    aligned = canonical_align_y(pts)
    hip_vec = np.median(aligned[:, 8, :] - aligned[:, 7, :], axis=0)
    assert abs(hip_vec[2]) < 1e-4
    assert hip_vec[0] > 0.0


def test_random_view_negative_deg_raises():
    with pytest.raises(ValueError):
        random_view(np.zeros((10, 13, 3)), max_deg=-5.0)


def test_augmentation_contradiction_and_unknown_yaml_key_rejected(tmp_path):
    cfg = AugmentationConfig(use_random_y_rotation=True, use_canonical_alignment=True)
    with pytest.raises(ValueError):
        cfg.validate()

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("pose:\n  nonexistent_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)
