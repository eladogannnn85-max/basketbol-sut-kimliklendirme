"""Eklem açıları, visibility maskeleme, NaN temizleme, kemik normalizasyonu ve ayna çevirme testleri."""

import numpy as np
import pytest

from shot_id.features.angles import (
    JOINTS,
    angle_features,
    clean_series,
    joint_angle,
    prepare_clip,
    resample_time,
)
from shot_id.pose.extract import flip_landmarks_horizontal


def test_joint_angle_right_angle():
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0]])
    c = np.array([[0.0, 1.0, 0.0]])
    deg = joint_angle(a, b, c)
    assert np.isclose(deg[0], 90.0, atol=1e-4)


def test_angle_features_masks_low_visibility():
    kp = np.ones((16, 33, 4), dtype=np.float32)
    kp[:, :, :3] = 0.0
    kp[:, 12, :3] = [0.0, 1.0, 0.0]
    kp[:, 14, :3] = [0.0, 0.0, 0.0]
    kp[:, 16, :3] = [1.0, 0.0, 0.0]
    kp[4, 16, 3] = 0.1
    angles = angle_features(kp, side="R", min_vis=0.5)
    assert angles.shape == (16, 3)
    assert np.isnan(angles[4, 0])
    assert np.isclose(angles[0, 0], 90.0, atol=1e-4)


def test_clean_series_interpolates_nans_and_validates_window():
    x = np.tile(np.linspace(10.0, 50.0, 20)[:, None], (1, 3))
    x[5, 0] = np.nan
    x[6, 0] = np.nan
    cleaned = clean_series(x, window=5, poly=2)
    assert not np.isnan(cleaned).any()
    assert cleaned.shape == (20, 3)

    with pytest.raises(ValueError):
        clean_series(x, window=4, poly=2)


def test_prepare_clip_masks_visibility_and_normalizes_all_bones():
    world = np.zeros((30, 33, 4), dtype=np.float32)
    world[..., 3] = 1.0
    world[:, 23, :3] = [-0.15, 0.0, 0.0]
    world[:, 24, :3] = [0.15, 0.0, 0.0]
    world[:, 11, :3] = [-0.2, -0.5, 0.0]
    world[:, 12, :3] = [0.2, -0.5, 0.0]
    world[:, 14, :3] = [0.4, -0.5, 0.0]
    world[:, 16, :3] = [0.9, -0.5, 0.0]
    # Düşük visibility bozuk kareyi maskelemeli
    world[10, 14, :3] = [99.0, 99.0, 99.0]
    world[10, 14, 3] = 0.05

    normed = prepare_clip(world, length=64, min_vis=0.5, normalize_bones=True)
    assert normed.shape == (64, len(JOINTS), 3)
    assert np.isfinite(normed).all()
    assert np.max(np.abs(normed)) < 5.0

    # Sağ üst kol (R_SH=2 -> R_EL=4) sabit uzunluk 0.55 olmalı
    bone = np.linalg.norm(normed[:, 4, :] - normed[:, 2, :], axis=-1)
    assert np.allclose(bone, 0.55, atol=1e-4)


def test_flip_landmarks_horizontal_swaps_sides_and_supports_pixel_width():
    kp = np.zeros((4, 33, 4), dtype=np.float32)
    kp[:, 12, :3] = [0.2, -0.5, 0.1]
    kp[:, 11, :3] = [-0.3, -0.5, 0.1]
    flipped = flip_landmarks_horizontal(kp)
    assert np.allclose(flipped[:, 11, :3], [-0.2, -0.5, 0.1])
    assert np.allclose(flipped[:, 12, :3], [0.3, -0.5, 0.1])

    pix = np.zeros((33, 4), dtype=np.float32)
    pix[12, 0] = 200.0
    flipped_pix = flip_landmarks_horizontal(pix, image_width=1000.0)
    assert np.isclose(flipped_pix[11, 0], 800.0)


def test_resample_time_shape():
    arr = np.zeros((25, 13, 3), dtype=np.float32)
    out = resample_time(arr, length=64)
    assert out.shape == (64, 13, 3)
