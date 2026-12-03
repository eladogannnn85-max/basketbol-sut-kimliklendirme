"""DTW baseline, retrieval metrikleri (Rank-1, mAP), kalibrasyon ve benzer oyuncu arama."""

from shot_id.eval.dtw_baseline import distance_matrix, dtw_distance
from shot_id.eval.metrics import (
    RetrievalReport,
    calibrate_similarity_score,
    chance_level,
    embedding_distance_matrix,
    evaluate_retrieval,
    rank1,
)
from shot_id.eval.search import (
    SimilarityMatch,
    find_similar_players,
    find_similar_shots,
)

__all__ = [
    "RetrievalReport",
    "SimilarityMatch",
    "calibrate_similarity_score",
    "chance_level",
    "distance_matrix",
    "dtw_distance",
    "embedding_distance_matrix",
    "evaluate_retrieval",
    "find_similar_players",
    "find_similar_shots",
    "rank1",
]
