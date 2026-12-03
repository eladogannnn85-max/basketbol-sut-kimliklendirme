"""Eklem açısı hesabı, NaN interpolasyonu, Savitzky-Golay ve iskelet normalizasyonu."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

# MediaPipe Pose indeksleri
NOSE = 0
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28

# 33 MediaPipe noktasından seçilen 13 çekirdek eklem
JOINTS: list[int] = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# Seçilen 13 eklemdeki yerel indekslere göre kemik bağlantıları
EDGES: list[tuple[int, int]] = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
    (1, 7), (2, 8), (7, 8),
    (7, 9), (9, 11), (8, 10), (10, 12),
    (0, 1), (0, 2),
]


def _unit_dir(vec: np.ndarray) -> np.ndarray:
    """Sıfır-norm korumalı birim yön vektörü."""
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, vec / np.maximum(norm, 1e-6), 0.0)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """b eklemindeki açıyı (derece) hesaplar. a, b, c: (..., D), D = 2 veya 3."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    safe_denom = np.where(denom < 1e-8, np.nan, denom)
    cos = np.clip(np.sum(ba * bc, axis=-1) / safe_denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def angle_features(
    kp: np.ndarray,
    side: str = "R",
    min_vis: float = 0.5,
    dims: int = 3,
) -> np.ndarray:
    """(T, 33, 4) dizisinden atış tarafı için 3 açı çıkarır: (T, 3) -> [dirsek, omuz, diz]."""
    side_upper = side.upper()
    if side_upper not in {"R", "L"}:
        raise ValueError(f"Geçersiz taraf '{side}'. 'R' veya 'L' olmalıdır.")

    idx = {
        "R": (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN),
        "L": (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN),
    }[side_upper]
    sh, el, wr, hip, kn, an = idx
    xyz, vis = kp[..., :dims], kp[..., 3]

    def _masked_angle(a: int, b: int, c: int) -> np.ndarray:
        out = joint_angle(xyz[:, a], xyz[:, b], xyz[:, c])
        bad = np.any(np.stack([vis[:, a], vis[:, b], vis[:, c]]) < min_vis, axis=0)
        out[bad] = np.nan
        return out

    return np.stack(
        [
            _masked_angle(sh, el, wr),
            _masked_angle(hip, sh, el),
            _masked_angle(hip, kn, an),
        ],
        axis=1,
    )


def clean_series(
    x: np.ndarray,
    window: int = 9,
    poly: int = 2,
    min_valid_frames: int | None = None,
) -> np.ndarray:
    """(T, C) zaman serisindeki NaN'ları doğrusal doldurur ve Savitzky-Golay ile yumuşatır."""
    if x.ndim != 2:
        raise ValueError(f"2B dizi bekleniyor (T, C), gelen şekil: {x.shape}")
    if window < 3 or window % 2 == 0:
        raise ValueError(f"Savitzky-Golay window tek sayı ve >= 3 olmalıdır, gelen: {window}")
    if poly < 0 or poly >= window:
        raise ValueError(f"Savitzky-Golay poly [0, window) aralığında olmalıdır, gelen: {poly}")
    if len(x) < window:
        raise ValueError(f"Klip uzunluğu ({len(x)}) Savitzky-Golay penceresinden ({window}) kısa.")

    min_valid = window if min_valid_frames is None else min_valid_frames
    out = x.astype(np.float32, copy=True)
    t = np.arange(len(out))
    for c in range(out.shape[1]):
        valid = ~np.isnan(out[:, c])
        if int(valid.sum()) < min_valid:
            raise ValueError(
                f"Kanal {c} için yetersiz geçerli kare ({int(valid.sum())} < {min_valid})."
            )
        out[:, c] = np.interp(t, t[valid], out[valid, c])
        out[:, c] = savgol_filter(out[:, c], window, poly)
    return out


def resample_time(x: np.ndarray, length: int = 64) -> np.ndarray:
    """Zamanı [0, 1] aralığına normalize edip sabit kare sayısına getirir. x: (T, ...)."""
    if length < 2:
        raise ValueError("length en az 2 olmalıdır.")
    t_len = len(x)
    if t_len == 0:
        raise ValueError("Boş dizi yeniden örneklenemez.")
    flat = x.reshape(t_len, -1)
    src = np.linspace(0.0, 1.0, t_len)
    dst = np.linspace(0.0, 1.0, length)
    out = np.stack([np.interp(dst, src, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((length,) + x.shape[1:])


def normalize_bone_lengths(skeleton: np.ndarray) -> np.ndarray:
    """Shortcut learning'i önlemek için tüm 13-eklem kemik uzunluklarını sabit birim ölçeğe getirir.

    Kalça orta noktasından başlayarak kalça genişliği, gövde/omuzlar, boyun/baş,
    kollar ve bacakların yön vektörlerini korur; tüm kemikleri standart oranlara sabitler.
    """
    if skeleton.ndim != 3 or skeleton.shape[1:] != (len(JOINTS), 3):
        raise ValueError(f"(T, {len(JOINTS)}, 3) bekleniyor, gelen: {skeleton.shape}")

    orig = skeleton.copy()
    normed = np.zeros_like(skeleton, dtype=np.float32)

    # 1) Kalça merkezi -> sol kalça (7), sağ kalça (8) sabit yarım genişlik (0.25)
    hip_center = (orig[:, 7, :] + orig[:, 8, :]) / 2.0
    normed[:, 7, :] = 0.25 * _unit_dir(orig[:, 7, :] - hip_center)
    normed[:, 8, :] = 0.25 * _unit_dir(orig[:, 8, :] - hip_center)

    # 2) Kalça merkezinden omuz merkezine gövde yönü (sabit uzunluk 1.0) + omuz genişliği (0.3)
    sh_center_orig = (orig[:, 1, :] + orig[:, 2, :]) / 2.0
    sh_center_norm = 1.0 * _unit_dir(sh_center_orig - hip_center)
    normed[:, 1, :] = sh_center_norm + 0.3 * _unit_dir(orig[:, 1, :] - sh_center_orig)
    normed[:, 2, :] = sh_center_norm + 0.3 * _unit_dir(orig[:, 2, :] - sh_center_orig)

    # 3) Baş/burun (0): omuz merkezinden sabit uzaklık (0.35)
    normed[:, 0, :] = sh_center_norm + 0.35 * _unit_dir(orig[:, 0, :] - sh_center_orig)

    # 4) Kollar ve bacaklar: sabit birim kemik uzunlukları (0.55)
    limb_chains = (
        ((1, 3), (3, 5)),   # Sol kol
        ((2, 4), (4, 6)),   # Sağ kol
        ((7, 9), (9, 11)),  # Sol bacak
        ((8, 10), (10, 12)),  # Sağ bacak
    )
    for chain in limb_chains:
        for parent, child in chain:
            normed[:, child, :] = normed[:, parent, :] + 0.55 * _unit_dir(
                orig[:, child, :] - orig[:, parent, :]
            )

    return normed


def prepare_clip(
    world: np.ndarray,
    length: int = 64,
    min_valid_frames: int = 5,
    min_vis: float = 0.5,
    normalize_bones: bool = False,
    smooth: bool = False,
    savgol_window: int = 9,
    savgol_poly: int = 2,
) -> np.ndarray:
    """(T, 33, 4) world koordinatlarını (length, 13, 3) normalize iskelete çevirir.

    Adımlar:
        1) Düşük visibility (< min_vis) noktalarını NaN olarak maskele
        2) NaN değerleri zaman ekseninde doğrusal doldur (isteğe bağlı Savitzky-Golay)
        3) Kalça orta noktasını orijine taşı ve medyan gövde uzunluğuna böl
        4) Sabit uzunluğa yeniden örnekle
        5) İsteğe bağlı kemik uzunluğu normalizasyonu (resampling sonrası uzunluğu korumak için)
    """
    if world.ndim != 3 or world.shape[1] < 29 or world.shape[2] < 4:
        raise ValueError(f"(T, 33, 4) bekleniyor, gelen: {world.shape}")
    if len(world) == 0:
        raise ValueError("Boş klip işlenemez.")
    if min_valid_frames < 1:
        raise ValueError("min_valid_frames en az 1 olmalıdır.")

    xyz = world[:, :, :3].astype(np.float32, copy=True)
    vis = world[:, :, 3]
    xyz[vis < min_vis] = np.nan

    t = np.arange(len(xyz))
    needed_joints = sorted(set(JOINTS) | {L_SH, R_SH, L_HIP, R_HIP})
    for j in needed_joints:
        for c in range(3):
            valid = ~np.isnan(xyz[:, j, c])
            if int(valid.sum()) < min_valid_frames:
                raise ValueError(f"Eklem {j} kanal {c} için yetersiz geçerli kare.")
            xyz[:, j, c] = np.interp(t, t[valid], xyz[valid, j, c])

    if smooth and len(xyz) >= savgol_window:
        for j in needed_joints:
            for c in range(3):
                xyz[:, j, c] = savgol_filter(xyz[:, j, c], savgol_window, savgol_poly)

    hip_center = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2.0
    shoulder_center = (xyz[:, L_SH] + xyz[:, R_SH]) / 2.0
    torso = float(np.median(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    xyz = (xyz - hip_center[:, None, :]) / max(torso, 1e-6)

    selected = resample_time(xyz[:, JOINTS, :], length=length).astype(np.float32)
    if normalize_bones:
        selected = normalize_bone_lengths(selected)

    return selected
