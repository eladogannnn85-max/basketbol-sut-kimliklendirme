"""Referans oyuncuya benzer şut mekaniğine sahip klipleri/oyuncuları bulma motoru.

Hocanın yönlendirmesi (transcript-14654-full.txt):
    Belirli bir oyuncunun (ör. referans sporcu) postür ve şut imzasını çıkarıp,
    başka videolarda benzer kinematik imzaya sahip yeni oyuncuları bulmak.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from shot_id.eval.metrics import calibrate_similarity_score


@dataclass(frozen=True)
class SimilarityMatch:
    """Benzerlik araması sonucu."""

    clip_id: str
    player_id: str
    distance: float
    cosine_similarity: float


def _search_l2(
    query_emb: np.ndarray,
    gallery_embs: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """FAISS varsa FAISS IndexFlatL2, yoksa NumPy ile en yakın K komşuyu bulur."""
    q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
    g = np.asarray(gallery_embs, dtype=np.float32)
    if g.ndim != 2 or g.shape[1] != q.shape[1]:
        raise ValueError(f"Embedding boyutları uyuşmuyor: query {q.shape}, gallery {g.shape}")
    k = min(top_k, len(g))
    if k == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

    try:
        import faiss  # type: ignore

        index = faiss.IndexFlatL2(g.shape[1])
        index.add(g)
        sq_dists, indices = index.search(q, k)
        return indices[0], np.sqrt(np.maximum(sq_dists[0], 0.0))
    except ImportError:
        dists = np.linalg.norm(g - q, axis=1)
        order = np.argsort(dists, kind="stable")[:k]
        return order, dists[order]


def find_similar_shots(
    query_embedding: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_clip_ids: Sequence[str],
    gallery_player_ids: Sequence[str],
    exclude_player_id: str | None = None,
    top_k: int = 5,
) -> list[SimilarityMatch]:
    """Referans şut embedding'ine en yakın şut kliplerini döner."""
    if top_k < 1:
        raise ValueError("top_k en az 1 olmalıdır.")
    q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    if gallery_embeddings.ndim != 2:
        raise ValueError(f"gallery_embeddings 2B olmalıdır, gelen: {gallery_embeddings.shape}")
    n = len(gallery_embeddings)
    if not (len(gallery_clip_ids) == n and len(gallery_player_ids) == n):
        raise ValueError("Galeri embedding, clip_id ve player_id uzunlukları eşit olmalıdır.")
    if not (np.isfinite(q_vec).all() and np.isfinite(gallery_embeddings).all()):
        raise ValueError("Embedding dizileri NaN veya Inf içeremez.")

    mask = np.ones(n, dtype=bool)
    if exclude_player_id is not None:
        mask &= np.asarray(gallery_player_ids) != exclude_player_id

    valid_idx = np.where(mask)[0]
    if len(valid_idx) == 0:
        return []

    filtered_embs = gallery_embeddings[valid_idx]
    local_idx, dists = _search_l2(q_vec, filtered_embs, top_k=top_k)

    q_norm = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
    matches: list[SimilarityMatch] = []
    for loc, dist in zip(local_idx, dists):
        orig_i = int(valid_idx[loc])
        g_vec = gallery_embeddings[orig_i]
        g_norm = g_vec / max(float(np.linalg.norm(g_vec)), 1e-8)
        cos_sim = float(np.dot(q_norm, g_norm))
        matches.append(
            SimilarityMatch(
                clip_id=str(gallery_clip_ids[orig_i]),
                player_id=str(gallery_player_ids[orig_i]),
                distance=float(dist),
                cosine_similarity=cos_sim,
            )
        )
    return matches


def find_similar_players(
    reference_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_player_ids: Sequence[str],
    exclude_player_id: str | None = None,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Referans oyuncunun tüm şutlarının ortalama imzasına en yakın oyuncuları sıralar."""
    if top_k < 1:
        raise ValueError("top_k en az 1 olmalıdır.")
    ref = np.asarray(reference_embeddings, dtype=np.float32)
    gal = np.asarray(gallery_embeddings, dtype=np.float32)
    if ref.ndim != 2 or len(ref) == 0:
        raise ValueError("reference_embeddings boş olmayan 2B (M, D) dizi olmalıdır.")
    if gal.ndim != 2 or gal.shape[1] != ref.shape[1]:
        raise ValueError("gallery_embeddings boyutları reference_embeddings ile uyuşmuyor.")
    if len(gal) != len(gallery_player_ids):
        raise ValueError("gallery_embeddings ve gallery_player_ids uzunlukları eşit olmalıdır.")
    if not (np.isfinite(ref).all() and np.isfinite(gal).all()):
        raise ValueError("Embedding dizileri NaN veya Inf içeremez.")

    centroid = np.mean(ref, axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-8:
        centroid = centroid / norm

    by_player: dict[str, list[np.ndarray]] = defaultdict(list)
    for emb, pid in zip(gal, gallery_player_ids):
        if exclude_player_id is not None and pid == exclude_player_id:
            continue
        by_player[str(pid)].append(emb)

    ranked: list[tuple[str, float]] = []
    for pid, embs in by_player.items():
        p_cent = np.mean(np.stack(embs), axis=0)
        p_norm = float(np.linalg.norm(p_cent))
        if p_norm > 1e-8:
            p_cent = p_cent / p_norm
        ranked.append((pid, float(np.linalg.norm(p_cent - centroid))))

    ranked.sort(key=lambda item: item[1])
    return ranked[:top_k]


def calibrate_candidate_against_reference(
    candidate_embedding: np.ndarray,
    reference_embeddings: np.ndarray,
    other_player_embeddings: np.ndarray,
) -> dict[str, float | str]:
    """Aday oyuncunun şutunu referans oyuncunun iç/dış dağılımına göre percentile kalibre eder."""
    cand = np.asarray(candidate_embedding, dtype=np.float32).reshape(-1)
    ref = np.asarray(reference_embeddings, dtype=np.float32)
    other = np.asarray(other_player_embeddings, dtype=np.float32)
    if len(ref) < 2:
        raise ValueError("İç değişkenlik dağılımı için en az 2 referans şut gerekir.")
    if len(other) == 0:
        raise ValueError("Dış değişkenlik dağılımı için en az 1 diğer oyuncu şutu gerekir.")

    ref_centroid = np.mean(ref, axis=0)
    cand_dist = float(np.linalg.norm(cand - ref_centroid))
    intra_dists = [
        float(np.linalg.norm(ref[i] - ref[j]))
        for i in range(len(ref))
        for j in range(i + 1, len(ref))
    ]
    inter_dists = np.linalg.norm(other - ref_centroid[None, :], axis=1).tolist()
    return calibrate_similarity_score(cand_dist, intra_dists, inter_dists)
