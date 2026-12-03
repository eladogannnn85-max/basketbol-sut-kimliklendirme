"""Sentetik kamera açısı artırma (düşey Y-ekseni döndürme) ve kanonik hizalama ablation yardımcısı."""

from __future__ import annotations

import numpy as np


def rotate_y(points: np.ndarray, deg: float) -> np.ndarray:
    """points: (..., 3) koordinatlarını düşey (y) eksen etrafında deg derece döndürür.

    MediaPipe world koordinatlarında y düşey eksendir. Bir klibin tüm karelerine
    aynı dönüşüm açısı uygulanmalıdır.

    UYARI (Bölüm 5): Kanonik hizalama ile rastgele Y-döndürmeyi aynı hatta kullanmayın.
    """
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=points.dtype if np.issubdtype(points.dtype, np.floating) else np.float32,
    )
    return points @ rot.T


def random_view(
    points: np.ndarray,
    max_deg: float = 60.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """(T, J, 3) iskelet dizisini [-max_deg, +max_deg] aralığında rastgele döndürür."""
    if max_deg < 0.0:
        raise ValueError("max_deg negatif olamaz.")
    generator = rng or np.random.default_rng()
    angle = float(generator.uniform(-max_deg, max_deg))
    return rotate_y(points, angle)


def canonical_align_y(points: np.ndarray, left_hip_idx: int = 7, right_hip_idx: int = 8) -> np.ndarray:
    """Ablation için iskeleti kalça vektörü +X yönüne bakacak şekilde Y-ekseninde hizalar.

    UYARI (Bölüm 5): Yan profil çekimlerde kalçalar üst üste binebileceğinden kararsızdır;
    yalnızca ablation deneyi için kullanılır ve `random_view` ile birlikte kullanılamaz.
    """
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"(T, V, 3) bekleniyor, gelen: {points.shape}")
    hip_vec = np.median(points[:, right_hip_idx, :] - points[:, left_hip_idx, :], axis=0)
    dx, dz = float(hip_vec[0]), float(hip_vec[2])
    if abs(dx) < 1e-6 and abs(dz) < 1e-6:
        return points.copy()
    yaw_deg = float(np.degrees(np.arctan2(dz, dx)))
    return rotate_y(points, yaw_deg)
