import csv
import json

import numpy as np
import pytest

from shot_id.config import ProjectConfig
from shot_id.data.metadata import REQUIRED_COLUMNS, ClipRecord
from shot_id.eval.dtw_baseline import dtw_distance, prepare_angle_series
from shot_id.eval.human_alignment import (
    POOL_COLUMNS,
    RATING_COLUMNS,
    SCORE_COLUMNS,
    evaluate_alignment,
    load_pool,
    load_ratings,
    load_scores,
    main,
    ndcg_at_5,
)
from shot_id.pose.extract import flip_landmarks_horizontal


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def record(clip, player, shot, view="0deg", hand="R"):
    return ClipRecord(
        clip_id=clip, player_id=player, session_id="S1", camera_view=view,
        fps=60, source="synthetic_test", shooting_hand=hand, shot_id=shot, consent_code="test",
    )


def test_pool_checks_athlete_and_physical_shot(tmp_path):
    records = {
        "Q": record("Q", "P01", "01"),
        "A": record("A", "P02", "01"),
        "A45": record("A45", "P02", "01", view="45deg"),
        "C": record("C", "P01", "02"),
    }
    path = tmp_path / "pool.csv"
    write_csv(path, POOL_COLUMNS, [("Q", "A")])
    # The same local shot/session name is legal across two different athletes.
    assert load_pool(path, records) == {"Q": {"A"}}
    write_csv(path, POOL_COLUMNS, [("Q", "C")])
    with pytest.raises(ValueError, match="farklı sporculardan"):
        load_pool(path, records)
    write_csv(path, POOL_COLUMNS, [("Q", "A"), ("Q", "A45")])
    with pytest.raises(ValueError, match="aynı fiziksel aday şut"):
        load_pool(path, records)


def test_compare_counts_agreement_per_query_and_retains_incomplete_queries(tmp_path):
    pools = {query: {f"C{i}" for i in range(5)} for query in ("Q1", "Q2", "Q3")}
    pairs = [(query, f"C{i}", i) for query in pools for i in range(5)]
    labels = [(query, candidate, rater, max(1, 4 - i))
              for query, candidate, i in pairs for rater in ("A1", "A2")
              if (query, candidate, rater) != ("Q3", "C2", "A2")]
    ratings_path = write_csv(tmp_path / "ratings.csv", RATING_COLUMNS, labels)
    baseline = write_csv(tmp_path / "dtw.csv", SCORE_COLUMNS, [
        (query, candidate, "DTW", i, "distance") for query, candidate, i in pairs
    ])
    alternative = write_csv(tmp_path / "model.csv", SCORE_COLUMNS, [
        (query, candidate, "Encoder", i, "similarity") for query, candidate, i in pairs
        if (query, candidate) != ("Q2", "C2")
    ])
    report = evaluate_alignment(
        pools, load_ratings(ratings_path, pools, 4), load_scores([baseline, alternative], pools)
    )
    assert report["queries_scored_on_common_pool"] == 1
    assert report["query_rater_pairs_evaluable"] == 3
    scored, missing_scores, missing_ratings = report["queries"]
    assert scored["coach_agreement"]["rater_pairs_evaluable"] == 1
    assert scored["coach_agreement"]["tau_b_mean"] == pytest.approx(1)
    assert scored["metrics"]["DTW"]["ndcg_at_5"] == pytest.approx(1)
    assert scored["metrics"]["DTW"]["spearman_rho"] > 0.95
    assert scored["metrics"]["Encoder"]["spearman_rho"] < -0.95
    assert missing_scores["status"] == "missing_model_scores"
    assert missing_ratings["status"] == "insufficient_coach_ratings"


def test_tied_predictions_at_cutoff_and_equal_coach_grades():
    grades = [4, 3, 2, 2, 1, 4]
    scores = [6, 5, 4, 3, 1, 1]
    assert ndcg_at_5(grades, scores) == pytest.approx(ndcg_at_5(grades[::-1], scores[::-1]))
    pools = {"Q": {str(i) for i in range(5)}}
    ratings = {("Q", str(i)): {"A1": 3, "A2": 3} for i in range(5)}
    report = evaluate_alignment(pools, ratings, {"DTW": {("Q", str(i)): i for i in range(5)}})
    assert report["queries"][0]["status"] == "no_grade_variation"
    assert report["queries"][0]["coach_agreement"]["rater_pairs_evaluable"] == 0
    assert report["summary"]["DTW"]["ndcg_at_5"]["macro_average"] is None


def test_loaders_reject_empty_method_and_wrong_rating_scale(tmp_path):
    pools = {"Q": {"A"}}
    scores = write_csv(tmp_path / "scores.csv", SCORE_COLUMNS, [])
    with pytest.raises(ValueError, match="yöntem skoru yok"):
        load_scores([scores], pools)
    ratings = write_csv(tmp_path / "ratings.csv", RATING_COLUMNS, [("Q", "A", "C1", 5)])
    with pytest.raises(ValueError, match="1–4"):
        load_ratings(ratings, pools, 4)
    assert load_ratings(ratings, pools, 5)[("Q", "A")]["C1"] == 5


def test_cli_reuses_dtw_features_and_reports_missing_keypoints(tmp_path, capsys):
    records = [record("Q", "P01", "01"), record("A", "P02", "01", hand="L"),
               record("B", "P03", "01")]
    metadata = write_csv(tmp_path / "metadata.csv", REQUIRED_COLUMNS, [
        tuple(getattr(clip, column) for column in REQUIRED_COLUMNS) for clip in records
    ])
    pool = write_csv(tmp_path / "pool.csv", POOL_COLUMNS, [("Q", "A"), ("Q", "B")])
    world_q = np.zeros((12, 33, 4), dtype=np.float32)
    world_q[..., 3] = 1
    world_q[:, 14, :3] = [0.2, 0.25, 0]
    world_q[:, 16, :3] = [0.42, 0.5, 0.1]
    world_q[:, 24, :3] = [0, 1, 0]
    world_q[:, 26, :3] = [0, 2, 0.12]
    world_q[:, 28, :3] = [0.1, 3, 0]
    world_a = world_q.copy()
    world_a[:, 16, 1] += 0.2
    np.savez(tmp_path / "Q.npz", world=world_q)
    np.savez(tmp_path / "A.npz", world=flip_landmarks_horizontal(world_a))

    common = ["--metadata", str(metadata), "--pool", str(pool)]
    main(["dtw-scores", *common, "--keypoints-dir", str(tmp_path)])
    output = capsys.readouterr()
    row, = list(csv.DictReader(output.out.splitlines()))
    assert "Atlanan klip B" in output.err
    assert row["candidate_id"] == "A"
    cfg = ProjectConfig()
    expected = dtw_distance(prepare_angle_series(world_q, cfg), prepare_angle_series(world_a, cfg))
    assert float(row["score"]) == pytest.approx(expected)

    scores = tmp_path / "scores.csv"
    scores.write_text(output.out, encoding="utf-8")
    ratings = write_csv(tmp_path / "ratings.csv", RATING_COLUMNS, [])
    main(["evaluate", *common, "--ratings", str(ratings), "--scores", str(scores)])
    report = json.loads(capsys.readouterr().out)
    assert report["queries"][0]["status"] == "fewer_than_five_candidates"
    assert report["queries"][0]["missing_scores_by_method"] == {"DTW": 1}
