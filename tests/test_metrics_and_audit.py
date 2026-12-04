"""Retrieval metrikleri, kalibrasyon, benzer oyuncu arama, demo benchmark ve öz-eleştiri testleri."""

import numpy as np

from shot_id.agents.self_critique import ExperimentAuditContext, run_self_critique
from shot_id.config import ProjectConfig
from shot_id.eval.metrics import (
    RetrievalReport,
    evaluate_probe_gallery,
    evaluate_retrieval,
)
from shot_id.eval.search import (
    calibrate_candidate_against_reference,
    find_similar_players,
    find_similar_shots,
)
from shot_id.pipelines.benchmark import run_benchmark


def test_evaluate_probe_gallery_and_retrieval():
    embs = np.array(
        [
            [1.0, 0.0],
            [0.98, 0.1],
            [0.0, 1.0],
            [0.1, 0.98],
        ],
        dtype=np.float32,
    )
    dist = np.linalg.norm(embs[:, None, :] - embs[None, :, :], axis=-1)
    labels = ["P01", "P01", "P02", "P02"]
    groups = ["P01::S1", "P01::S2", "P02::S1", "P02::S2"]
    views = ["0deg", "90deg", "0deg", "90deg"]

    report = evaluate_retrieval(dist, labels, groups, views=views)
    assert report.rank1 == 1.0
    assert report.map_score == 1.0
    assert report.chance_level == 0.5
    assert report.num_queries == 4

    pg_dist = dist[[1, 3]][:, [0, 2]]
    pg_report = evaluate_probe_gallery(
        dist_qg=pg_dist,
        query_labels=["P01", "P02"],
        query_groups=["P01::S2", "P02::S2"],
        gallery_labels=["P01", "P02"],
        gallery_groups=["P01::S1", "P02::S1"],
        query_views=["90deg", "90deg"],
        gallery_views=["0deg", "0deg"],
    )
    assert pg_report.rank1 == 1.0
    assert pg_report.num_queries == 2


def test_same_shot_mask_is_scoped_to_player_and_skips_are_reported():
    dist = np.array([[0.2, 0.1, 0.05]], dtype=np.float32)
    report = evaluate_probe_gallery(
        dist_qg=dist,
        query_labels=["P01"],
        query_groups=["P01::S2"],
        gallery_labels=["P01", "P01", "P02"],
        gallery_groups=["P01::S1", "P01::S1", "P02::S1"],
        query_views=["90deg"],
        gallery_views=["0deg", "0deg", "0deg"],
        query_shot_ids=["shot_1"],
        gallery_shot_ids=["shot_1", "shot_2", "shot_1"],
    )
    assert report.rank1 == 0.0
    assert report.chance_level == 0.5
    assert report.num_queries == 1
    assert report.num_skipped_queries == 0


def test_evaluation_reports_player_without_valid_gallery_query():
    report = evaluate_probe_gallery(
        dist_qg=np.array([[0.1]], dtype=np.float32),
        query_labels=["P01"],
        query_groups=["P01::S2"],
        gallery_labels=["P02"],
        gallery_groups=["P02::S1"],
    )
    assert np.isnan(report.rank1)
    assert report.num_queries == 0
    assert report.num_skipped_queries == 1
    assert report.players_without_valid_queries == ("P01",)
    audit = run_self_critique(
        ExperimentAuditContext(
            train_sessions=["P02::S1"],
            test_sessions=["P01::S2"],
            cross_view_enabled=True,
            dtw_report=report,
            model_report=report,
            bone_length_ablation_run=True,
            use_random_y_rotation=True,
            use_canonical_alignment=False,
        )
    )
    assert "missing_player_coverage" in {finding.category for finding in audit.findings}


def test_calibrate_and_similar_players():
    ref = np.array([[1.0, 0.0], [0.96, 0.04], [0.98, 0.02]], dtype=np.float32)
    gal = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    pids = ["REF", "YOUNG_A", "YOUNG_B"]
    ranked = find_similar_players(ref, gal, pids, exclude_player_id="REF", top_k=2)
    assert ranked[0][0] == "YOUNG_A"

    shots = find_similar_shots(ref[0], gal, ["c0", "c1", "c2"], pids, exclude_player_id="REF", top_k=2)
    assert shots[0].clip_id == "c1"

    cal = calibrate_candidate_against_reference(gal[1], ref, gal[[2]])
    assert "yetenek ölçüsü değildir" in str(cal["note"])


def test_run_benchmark_demo_produces_finite_metrics():
    cfg = ProjectConfig()
    cfg.training.epochs = 2
    cfg.training.steps_per_epoch = 2
    cfg.training.players_per_batch = 4
    cfg.training.clips_per_player = 2

    res = run_benchmark(cfg=cfg, demo=True, ablation_paired_bone_norm=True)
    dtw_rep = res["dtw_report"]
    stgcn_rep = res["stgcn_report"]
    assert dtw_rep.num_queries > 0
    assert np.isfinite(dtw_rep.rank1)
    assert stgcn_rep.num_queries > 0
    assert np.isfinite(stgcn_rep.rank1)
    assert res["bone_ablation_report"] is not None
    assert not res["audit"].has_critical


def test_self_critique_flags_nan_and_leakage():
    broken = RetrievalReport(
        rank1=float("nan"),
        map_score=float("nan"),
        chance_level=0.5,
        num_queries=0,
        num_players=2,
        cross_view=True,
    )
    ctx = ExperimentAuditContext(
        train_sessions=["S1"],
        test_sessions=["S1", "S2"],
        cross_view_enabled=False,
        dtw_report=broken,
        model_report=None,
        bone_length_ablation_run=False,
        use_random_y_rotation=True,
        use_canonical_alignment=True,
    )
    report = run_self_critique(ctx)
    categories = {f.category for f in report.findings}
    assert report.has_critical
    assert "data_leakage" in categories
    assert "empty_or_nan_evaluation" in categories
    assert "augmentation_contradiction" in categories
    assert "shortcut_learning" in categories
