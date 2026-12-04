"""Retrieval metrikleri (Rank-1, mAP, şans seviyesi) ve percentile skor kalibrasyonu."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalReport:
    """Değerlendirme sonuçlarını şans seviyesiyle birlikte saklayan rapor."""

    rank1: float
    map_score: float
    chance_level: float
    num_queries: int
    num_players: int
    cross_view: bool
    num_skipped_queries: int = 0
    players_without_valid_queries: tuple[str, ...] = ()


def chance_level(labels: Sequence) -> float:
    """Rastgele tahminin beklenen doğruluk oranı (1 / galeri oyuncu sayısı)."""
    n_players = len(np.unique(np.asarray(labels)))
    if n_players == 0:
        return float("nan")
    return 1.0 / float(n_players)


def embedding_distance_matrix(
    queries: np.ndarray,
    gallery: np.ndarray | None = None,
) -> np.ndarray:
    """(N_q, D) ve (N_g, D) embedding'ler arası L2 mesafe matrisi (N_q, N_g)."""
    g = queries if gallery is None else gallery
    diff = queries[:, None, :] - g[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _average_precision(sorted_relevant: np.ndarray) -> float:
    """Tek bir sorgu için Average Precision (AP) hesaplar."""
    total_rel = int(sorted_relevant.sum())
    if total_rel == 0:
        return 0.0
    cum_hits = np.cumsum(sorted_relevant)
    ranks = np.arange(1, len(sorted_relevant) + 1)
    precisions = cum_hits / ranks
    return float(precisions[sorted_relevant].sum() / total_rel)


def evaluate_probe_gallery(
    dist_qg: np.ndarray,
    query_labels: Sequence,
    query_groups: Sequence,
    gallery_labels: Sequence,
    gallery_groups: Sequence,
    query_views: Sequence | None = None,
    gallery_views: Sequence | None = None,
    query_shot_ids: Sequence[str] | None = None,
    gallery_shot_ids: Sequence[str] | None = None,
) -> RetrievalReport:
    """Sorgu x Galeri mesafe matrisi üzerinde sızıntısız Rank-1, mAP ve şans seviyesi hesaplar.

    Şans seviyesi, her sorgunun maskeleme sonrası erişebildiği farklı galeri kimlikleri
    için hesaplanır ve değerlendirilen sorgular üzerinden ortalanır.

    Maskeleme kuralları (Bölüm 6):
        1. Aynı oturumdaki (query_groups[q] == gallery_groups) galeri örnekleri elenir.
        2. Cross-view aktifse aynı kamera açısındaki örnekler elenir.
        3. Boş olmayan `shot_id` verilmişse aynı şutun farklı açısı da elenir.
    """
    q_lbl = np.asarray(query_labels)
    q_grp = np.asarray(query_groups)
    g_lbl = np.asarray(gallery_labels)
    g_grp = np.asarray(gallery_groups)

    if len(q_lbl) != len(q_grp):
        raise ValueError("query_labels ve query_groups uzunlukları eşit olmalıdır.")
    if len(g_lbl) != len(g_grp):
        raise ValueError("gallery_labels ve gallery_groups uzunlukları eşit olmalıdır.")
    if dist_qg.shape != (len(q_lbl), len(g_lbl)):
        raise ValueError(
            f"Mesafe matrisi ({len(q_lbl)}, {len(g_lbl)}) olmalı, gelen: {dist_qg.shape}"
        )
    if not np.isfinite(dist_qg).all():
        raise ValueError("Mesafe matrisi NaN veya Inf içeremez.")

    if (query_views is None) != (gallery_views is None):
        raise ValueError("query_views ve gallery_views birlikte verilmelidir.")
    q_vw = None if query_views is None else np.asarray(query_views)
    g_vw = None if gallery_views is None else np.asarray(gallery_views)
    if q_vw is not None and len(q_vw) != len(q_lbl):
        raise ValueError("query_views uzunluğu query_labels ile eşit olmalıdır.")
    if g_vw is not None and len(g_vw) != len(g_lbl):
        raise ValueError("gallery_views uzunluğu gallery_labels ile eşit olmalıdır.")

    if (query_shot_ids is None) != (gallery_shot_ids is None):
        raise ValueError("query_shot_ids ve gallery_shot_ids birlikte verilmelidir.")
    q_shots = None if query_shot_ids is None else np.asarray(query_shot_ids)
    g_shots = None if gallery_shot_ids is None else np.asarray(gallery_shot_ids)

    hits: list[bool] = []
    aps: list[float] = []
    query_chances: list[float] = []
    evaluated_players: set[str] = set()

    for q in range(len(q_lbl)):
        valid = g_grp != q_grp[q]
        if q_vw is not None and g_vw is not None:
            valid &= g_vw != q_vw[q]
        if q_shots is not None and g_shots is not None and str(q_shots[q]):
            same_player_same_shot = (g_lbl == q_lbl[q]) & (g_shots == q_shots[q])
            valid &= ~same_player_same_shot

        same_player = g_lbl == q_lbl[q]
        if not np.any(valid & same_player):
            continue

        eligible_players = np.unique(g_lbl[valid])
        if len(eligible_players) == 0:
            continue
        query_chances.append(1.0 / float(len(eligible_players)))
        evaluated_players.add(str(q_lbl[q]))

        gallery_indices = np.where(valid)[0]
        gallery_dists = dist_qg[q, gallery_indices]
        order = np.argsort(gallery_dists, kind="stable")
        ranked_labels = g_lbl[gallery_indices[order]]
        relevant = ranked_labels == q_lbl[q]

        hits.append(bool(relevant[0]))
        aps.append(_average_precision(relevant))

    n_players = len(np.unique(g_lbl))
    requested_players = {str(label) for label in q_lbl}
    players_without_valid_queries = tuple(sorted(requested_players - evaluated_players))
    return RetrievalReport(
        rank1=float(np.mean(hits)) if hits else float("nan"),
        map_score=float(np.mean(aps)) if aps else float("nan"),
        chance_level=float(np.mean(query_chances)) if query_chances else float("nan"),
        num_queries=len(hits),
        num_players=n_players,
        cross_view=q_vw is not None,
        num_skipped_queries=len(q_lbl) - len(hits),
        players_without_valid_queries=players_without_valid_queries,
    )


def evaluate_retrieval(
    dist: np.ndarray,
    labels: Sequence,
    groups: Sequence,
    views: Sequence | None = None,
    shot_ids: Sequence[str] | None = None,
) -> RetrievalReport:
    """Simetrik (N, N) leave-one-session-out retrieval değerlendirmesi."""
    return evaluate_probe_gallery(
        dist_qg=dist,
        query_labels=labels,
        query_groups=groups,
        gallery_labels=labels,
        gallery_groups=groups,
        query_views=views,
        gallery_views=views,
        query_shot_ids=shot_ids,
        gallery_shot_ids=shot_ids,
    )


def rank1(
    dist: np.ndarray,
    labels: Sequence,
    groups: Sequence,
    views: Sequence | None = None,
) -> tuple[float, int]:
    """Rehber Bölüm 10.3 uyumlu yardımcı: (Rank-1 doğruluk, değerlendirilen sorgu sayısı)."""
    report = evaluate_retrieval(dist, labels, groups, views=views)
    return report.rank1, report.num_queries


def calibrate_similarity_score(
    candidate_dist: float,
    intra_dists: Sequence[float],
    inter_dists: Sequence[float],
) -> dict[str, float | str]:
    """Aday mesafesini referans oyuncunun iç ve dış değişkenlik dağılımlarına göre kalibre eder."""
    if not np.isfinite(candidate_dist):
        raise ValueError("candidate_dist sonlu bir sayı olmalıdır.")
    intra = np.asarray(intra_dists, dtype=np.float64)
    inter = np.asarray(inter_dists, dtype=np.float64)
    if len(intra) == 0 or len(inter) == 0:
        raise ValueError("Kalibrasyon için hem intra_dists hem inter_dists boş olmamalıdır.")
    if not (np.isfinite(intra).all() and np.isfinite(inter).all()):
        raise ValueError("intra_dists ve inter_dists NaN veya Inf içeremez.")

    intra_percentile = float(np.mean(intra >= candidate_dist) * 100.0)
    inter_margin_percentile = float(np.mean(inter >= candidate_dist) * 100.0)

    return {
        "candidate_distance": float(candidate_dist),
        "intra_similarity_percentile": intra_percentile,
        "inter_closer_than_percentile": inter_margin_percentile,
        "intra_median": float(np.median(intra)),
        "inter_median": float(np.median(inter)),
        "note": "Bu bir kinematik imza kalibrasyon skorudur, yetenek ölçüsü değildir.",
    }
