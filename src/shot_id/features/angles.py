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


def _interpolate_finite_values(
    values: np.ndarray,
    min_valid_frames: int,
    max_gap_frames: int | None,
    context: str,
) -> np.ndarray:
    """Fill only bounded gaps in a 1D sequence of finite observations."""
    valid = np.isfinite(values)
    valid_count = int(valid.sum())
    if valid_count < min_valid_frames:
        raise ValueError(
            f"{context} için yetersiz geçerli kare ({valid_count} < {min_valid_frames})."
        )

    if max_gap_frames is not None:
        if type(max_gap_frames) is not int or max_gap_frames < 0:
            raise ValueError("max_gap_frames sıfır veya pozitif tam sayı ya da None olmalıdır.")
        missing = np.flatnonzero(~valid)
        if len(missing):
            runs = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1)
            longest_gap = max(len(run) for run in runs)
            if longest_gap > max_gap_frames:
                raise ValueError(
                    f"{context} için kesintisiz eksik veri aralığı çok uzun "
                    f"({longest_gap} > {max_gap_frames} kare)."
                )

    t = np.arange(len(values))
    return np.interp(t, t[valid], values[valid])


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
    if kp.ndim != 3 or kp.shape[1] < 29 or kp.shape[2] < 4:
        raise ValueError(f"(T, en az 29, en az 4) bekleniyor, gelen: {kp.shape}")
    if dims not in {2, 3}:
        raise ValueError("dims yalnızca 2 veya 3 olabilir.")
    if not np.isfinite(min_vis) or not 0.0 <= min_vis <= 1.0:
        raise ValueError("min_vis sonlu olmalı ve [0, 1] aralığında bulunmalıdır.")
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
        joint_indices = [a, b, c]
        joint_vis = vis[:, joint_indices]
        joint_xyz = xyz[:, joint_indices, :]
        bad = np.any(~np.isfinite(joint_vis) | (joint_vis < min_vis), axis=1)
        bad |= ~np.isfinite(joint_xyz).all(axis=(1, 2))
        out = np.full(len(kp), np.nan, dtype=np.float64)
        valid = ~bad
        if np.any(valid):
            out[valid] = joint_angle(xyz[valid, a], xyz[valid, b], xyz[valid, c])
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
    max_gap_frames: int | None = 5,
) -> np.ndarray:
    """(T, C) serisinde kısa, sonlu olmayan aralıkları doldurur ve yumuşatır."""
    if x.ndim != 2:
        raise ValueError(f"2B dizi bekleniyor (T, C), gelen şekil: {x.shape}")
    if window < 3 or window % 2 == 0:
        raise ValueError(f"Savitzky-Golay window tek sayı ve >= 3 olmalıdır, gelen: {window}")
    if poly < 0 or poly >= window:
        raise ValueError(f"Savitzky-Golay poly [0, window) aralığında olmalıdır, gelen: {poly}")
    if len(x) < window:
        raise ValueError(f"Klip uzunluğu ({len(x)}) Savitzky-Golay penceresinden ({window}) kısa.")
    if x.shape[1] < 1:
        raise ValueError("Zaman serisi en az bir kanal içermelidir.")

    min_valid = window if min_valid_frames is None else min_valid_frames
    if min_valid < 1:
        raise ValueError("min_valid_frames en az 1 olmalıdır.")
    if max_gap_frames is not None and (type(max_gap_frames) is not int or max_gap_frames < 0):
        raise ValueError("max_gap_frames sıfır veya pozitif tam sayı ya da None olmalıdır.")
    out = x.astype(np.float32, copy=True)
    for c in range(out.shape[1]):
        out[:, c] = _interpolate_finite_values(
            out[:, c], min_valid, max_gap_frames, f"Kanal {c}"
        )
        out[:, c] = savgol_filter(out[:, c], window, poly)
    return out


def clip_elapsed_ms(t_ms: np.ndarray, frames: int) -> np.ndarray:
    """Validate timestamps and return milliseconds relative to the first frame."""
    times = np.asarray(t_ms, dtype=np.float64)
    if (
        times.shape != (frames,)
        or frames < 2
        or not np.isfinite(times).all()
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError("t_ms en az iki kareyle eşleşmeli, sonlu ve kesin artan olmalıdır.")
    elapsed = times - times[0]
    if not np.isfinite(elapsed).all():
        raise ValueError("t_ms aralığı sonlu olmalıdır.")
    return elapsed


def resample_time(
    x: np.ndarray, length: int = 64, *, t_ms: np.ndarray | None = None
) -> np.ndarray:
    """Zamanı [0, 1] aralığına normalize edip sabit kare sayısına getirir. x: (T, ...)."""
    if length < 2:
        raise ValueError("length en az 2 olmalıdır.")
    t_len = len(x)
    if t_len == 0:
        raise ValueError("Boş dizi yeniden örneklenemez.")
    flat = x.reshape(t_len, -1)
    src = np.linspace(0.0, 1.0, t_len)
    if t_ms is not None:
        elapsed = clip_elapsed_ms(t_ms, t_len)
        src = elapsed / elapsed[-1]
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
    max_gap_frames: int | None = 5,
    *,
    t_ms: np.ndarray | None = None,
) -> np.ndarray:
    """(T, 33, 4) world koordinatlarını (length, 13, 3) normalize iskelete çevirir.

    Adımlar:
        1) Düşük visibility (< min_vis) noktalarını NaN olarak maskele
        2) En fazla max_gap_frames uzunluğundaki eksik aralıkları doğrusal doldur
        3) İsteğe bağlı Savitzky-Golay yumuşatma
        4) Kalça orta noktasını orijine taşı ve medyan gövde uzunluğuna böl
        5) Kare indeksine veya verilen t_ms eksenine göre yeniden örnekle
        6) İsteğe bağlı kemik uzunluğu normalizasyonu (resampling sonrası uzunluğu korumak için)
    """
    if world.ndim != 3 or world.shape[1] < 29 or world.shape[2] < 4:
        raise ValueError(f"(T, 33, 4) bekleniyor, gelen: {world.shape}")
    if len(world) == 0:
        raise ValueError("Boş klip işlenemez.")
    if min_valid_frames < 1:
        raise ValueError("min_valid_frames en az 1 olmalıdır.")
    if not np.isfinite(min_vis) or not 0.0 <= min_vis <= 1.0:
        raise ValueError("min_vis sonlu olmalı ve [0, 1] aralığında bulunmalıdır.")
    if max_gap_frames is not None and (type(max_gap_frames) is not int or max_gap_frames < 0):
        raise ValueError("max_gap_frames sıfır veya pozitif tam sayı ya da None olmalıdır.")
    if smooth:
        if savgol_window < 3 or savgol_window % 2 == 0:
            raise ValueError("savgol_window tek sayı ve en az 3 olmalıdır.")
        if savgol_poly < 0 or savgol_poly >= savgol_window:
            raise ValueError("savgol_poly [0, savgol_window) aralığında olmalıdır.")
        if len(world) < savgol_window:
            raise ValueError(
                f"Klip uzunluğu ({len(world)}) Savitzky-Golay penceresinden "
                f"({savgol_window}) kısa."
            )

    xyz = world[:, :, :3].astype(np.float32, copy=True)
    vis = world[:, :, 3]
    usable_visibility = np.isfinite(vis) & (vis >= min_vis)
    xyz[~usable_visibility] = np.nan
    xyz[~np.isfinite(xyz)] = np.nan

    needed_joints = sorted(set(JOINTS) | {L_SH, R_SH, L_HIP, R_HIP})
    for j in needed_joints:
        for c in range(3):
            xyz[:, j, c] = _interpolate_finite_values(
                xyz[:, j, c],
                min_valid_frames,
                max_gap_frames,
                f"Eklem {j} kanal {c}",
            )

    if smooth:
        for j in needed_joints:
            for c in range(3):
                xyz[:, j, c] = savgol_filter(xyz[:, j, c], savgol_window, savgol_poly)

    hip_center = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2.0
    shoulder_center = (xyz[:, L_SH] + xyz[:, R_SH]) / 2.0
    torso = float(np.median(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    if not np.isfinite(torso) or torso <= 1e-6:
        raise ValueError("Kalça-omuz gövde ölçeği sıfır veya geçersiz; klip normalize edilemez.")
    xyz = (xyz - hip_center[:, None, :]) / torso

    selected = resample_time(xyz[:, JOINTS, :], length=length, t_ms=t_ms).astype(np.float32)
    if normalize_bones:
        selected = normalize_bone_lengths(selected)

    return selected
