"""Çok kanallı Dynamic Time Warping (DTW) baseline mesafe hesaplaması."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Çok kanallı DTW mesafesi. a: (n, C), b: (m, C). Yol uzunluğuna normalize edilir."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("DTW girdileri 2 boyutlu olmalıdır: (T, C).")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Kanal sayıları uyuşmuyor: {a.shape[1]} != {b.shape[1]}")
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("Boş zaman serisi için DTW hesaplanamaz.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("DTW girdileri NaN veya Inf içeremez; önce clean_series uygulayın.")

    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(
                dp[i - 1, j],
                dp[i, j - 1],
                dp[i - 1, j - 1],
            )
    return float(dp[n, m] / (n + m))


def distance_matrix(series_list: Sequence[np.ndarray]) -> np.ndarray:
    """Tüm klip çiftleri için simetrik (N, N) DTW mesafe matrisi üretir."""
    n_clips = len(series_list)
    mat = np.zeros((n_clips, n_clips), dtype=np.float64)
    for i in range(n_clips):
        for j in range(i + 1, n_clips):
            dist = dtw_distance(series_list[i], series_list[j])
            mat[i, j] = mat[j, i] = dist
    return mat


def pairwise_dtw_distance(
    queries: Sequence[np.ndarray],
    gallery: Sequence[np.ndarray],
) -> np.ndarray:
    """Sorgu ve galeri dizileri arasında (N_query, N_gallery) DTW mesafe matrisi üretir."""
    mat = np.zeros((len(queries), len(gallery)), dtype=np.float64)
    for i, q_series in enumerate(queries):
        for j, g_series in enumerate(gallery):
            mat[i, j] = dtw_distance(q_series, g_series)
    return mat
