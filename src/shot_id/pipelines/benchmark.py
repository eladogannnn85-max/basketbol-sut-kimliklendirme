"""DTW baseline vs ST-GCN kıyaslama, ablation ve öz-eleştiri (self-critique) denetim koşucusu."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from shot_id.agents.self_critique import ExperimentAuditContext, run_self_critique
from shot_id.config import ProjectConfig, load_config
from shot_id.data.augment import rotate_y
from shot_id.data.metadata import load_metadata
from shot_id.data.splits import effective_session_keys, make_session_splits
from shot_id.eval.dtw_baseline import pairwise_dtw_distance
from shot_id.eval.metrics import embedding_distance_matrix, evaluate_probe_gallery
from shot_id.features.angles import (
    angle_features,
    clean_series,
    prepare_clip,
    resample_time,
)
from shot_id.pipelines.train import embed_sequences, train_encoder
from shot_id.pose.extract import flip_landmarks_horizontal


def _synthetic_demo_dataset(
    seed: int = 42,
) -> tuple[list[np.ndarray], list[str], list[str], list[str], list[str]]:
    """Kurulum ve boru hattını doğrulamak için sentetik çok-oturumlu, çok-açılı veri üretir."""
    rng = np.random.default_rng(seed)
    n_players = 6
    sessions = ["S1", "S2"]
    views = ["0deg", "45deg", "90deg"]
    view_deg = {"0deg": 0.0, "45deg": 45.0, "90deg": 90.0}
    t_len = 64

    worlds: list[np.ndarray] = []
    players: list[str] = []
    sess_ids: list[str] = []
    cam_views: list[str] = []
    shot_ids: list[str] = []

    t = np.linspace(0.0, 1.0, t_len)[:, None]
    for p in range(n_players):
        pid = f"P{p + 1:02d}"
        freq = 1.0 + 0.15 * p
        elbow_amp = 0.25 + 0.03 * p
        for s in sessions:
            for rep in range(2):
                shot_key = f"{pid}_{s}_rep{rep}"
                for v in views:
                    kp = np.zeros((t_len, 33, 4), dtype=np.float32)
                    kp[..., 3] = 0.99
                    kp[:, 23, :3] = [-0.12, 0.0, 0.0]
                    kp[:, 24, :3] = [0.12, 0.0, 0.0]
                    kp[:, 11, :3] = [-0.15, -0.55, 0.0]
                    kp[:, 12, :3] = [0.15, -0.55, 0.0]
                    kp[:, 0, :3] = [0.0, -0.75, 0.0]

                    phase = np.sin(np.pi * freq * t[:, 0])
                    kp[:, 14, 0] = 0.20 + 0.05 * phase
                    kp[:, 14, 1] = -0.60 - elbow_amp * phase
                    kp[:, 14, 2] = 0.15 * phase
                    kp[:, 16, 0] = 0.22 + 0.06 * phase
                    kp[:, 16, 1] = -0.85 - elbow_amp * 1.4 * phase
                    kp[:, 16, 2] = 0.25 * phase
                    kp[:, 13, :3] = [-0.22, -0.45, 0.0]
                    kp[:, 15, :3] = [-0.25, -0.35, 0.0]
                    kp[:, 25, 0] = -0.12
                    kp[:, 25, 1] = 0.40
                    kp[:, 25, 2] = 0.05 * phase
                    kp[:, 26, 0] = 0.12
                    kp[:, 26, 1] = 0.40
                    kp[:, 26, 2] = 0.05 * phase
                    kp[:, 27, :3] = [-0.12, 0.80, 0.0]
                    kp[:, 28, :3] = [0.12, 0.80, 0.0]

                    kp[:, :, :3] += rng.normal(0.0, 0.005, size=kp[:, :, :3].shape).astype(np.float32)
                    kp[:, :, :3] = rotate_y(kp[:, :, :3], view_deg[v])

                    worlds.append(kp)
                    players.append(pid)
                    sess_ids.append(s)
                    cam_views.append(v)
                    shot_ids.append(shot_key)

    return worlds, players, sess_ids, cam_views, shot_ids


def _prepare_dtw_series(world: np.ndarray, cfg: ProjectConfig) -> np.ndarray:
    ang = angle_features(world, side="R", min_vis=cfg.pose.min_visibility)
    cleaned = clean_series(
        ang,
        window=cfg.features.savgol_window,
        poly=cfg.features.savgol_polyorder,
        min_valid_frames=cfg.features.min_valid_frames,
        max_gap_frames=cfg.features.max_interp_gap_frames,
    )
    return resample_time(cleaned, length=cfg.features.sequence_length)


def run_benchmark(
    cfg: ProjectConfig,
    keypoints_dir: Path | None = None,
    metadata_csv: Path | None = None,
    demo: bool = False,
    ablation_paired_bone_norm: bool = False,
) -> dict[str, object]:
    """DTW baseline ve ST-GCN modelini probe(test)-gallery(train) protokolünde kıyaslar."""
    cfg.validate()
    if not cfg.evaluation.require_session_split:
        raise ValueError("Bölüm 6 gereği oturum bazlı bölme (`require_session_split=True`) zorunludur.")

    if demo or keypoints_dir is None or metadata_csv is None:
        worlds, player_ids, session_ids, camera_views, shot_ids = _synthetic_demo_dataset(
            cfg.training.seed
        )
        is_demo = True
    else:
        records = load_metadata(metadata_csv)
        worlds = []
        player_ids, session_ids, camera_views, shot_ids = [], [], [], []
        for rec in records:
            npz_path = keypoints_dir / f"{rec.clip_id}.npz"
            with np.load(npz_path) as data:
                world = data["world"]
            if rec.shooting_hand == "L":
                world = flip_landmarks_horizontal(world)
            worlds.append(world)
            player_ids.append(rec.player_id)
            session_ids.append(rec.session_id)
            camera_views.append(rec.camera_view)
            shot_ids.append(rec.shot_id)
        is_demo = False

    train_idx, test_idx = make_session_splits(
        player_ids, session_ids, shot_ids=shot_ids, seed=cfg.training.seed
    )
    eff_sessions = effective_session_keys(player_ids, session_ids)

    train_players = [player_ids[i] for i in train_idx]
    test_players = [player_ids[i] for i in test_idx]
    train_sessions = [eff_sessions[i] for i in train_idx]
    test_sessions = [eff_sessions[i] for i in test_idx]
    train_views = [camera_views[i] for i in train_idx] if cfg.evaluation.cross_view else None
    test_views = [camera_views[i] for i in test_idx] if cfg.evaluation.cross_view else None
    train_shots = [shot_ids[i] for i in train_idx]
    test_shots = [shot_ids[i] for i in test_idx]

    # 1) DTW Baseline (probe=test, gallery=train)
    dtw_train = [_prepare_dtw_series(worlds[i], cfg) for i in train_idx]
    dtw_test = [_prepare_dtw_series(worlds[i], cfg) for i in test_idx]
    dtw_dist = pairwise_dtw_distance(dtw_test, dtw_train)
    dtw_report = evaluate_probe_gallery(
        dist_qg=dtw_dist,
        query_labels=test_players,
        query_groups=test_sessions,
        gallery_labels=train_players,
        gallery_groups=train_sessions,
        query_views=test_views,
        gallery_views=train_views,
        query_shot_ids=test_shots,
        gallery_shot_ids=train_shots,
    )

    # 2) ST-GCN Modeli (probe=test, gallery=train)
    unique_players = sorted(set(player_ids))
    player_to_int = {p: i for i, p in enumerate(unique_players)}
    y_all = np.array([player_to_int[p] for p in player_ids], dtype=np.int64)

    def _run_stgcn(run_cfg: ProjectConfig) -> tuple[object, float]:
        x_train = np.stack(
            [
                prepare_clip(
                    worlds[i],
                    length=run_cfg.features.sequence_length,
                    min_valid_frames=run_cfg.features.min_valid_frames,
                    min_vis=run_cfg.pose.min_visibility,
                    normalize_bones=run_cfg.features.normalize_bones,
                    max_gap_frames=run_cfg.features.max_interp_gap_frames,
                )
                for i in train_idx
            ]
        )
        x_test = np.stack(
            [
                prepare_clip(
                    worlds[i],
                    length=run_cfg.features.sequence_length,
                    min_valid_frames=run_cfg.features.min_valid_frames,
                    min_vis=run_cfg.pose.min_visibility,
                    normalize_bones=run_cfg.features.normalize_bones,
                    max_gap_frames=run_cfg.features.max_interp_gap_frames,
                )
                for i in test_idx
            ]
        )
        model, losses = train_encoder(x_train, y_all[train_idx], cfg=run_cfg)
        train_emb = embed_sequences(
            model,
            x_train,
            device=run_cfg.training.device,
            canonical_align=run_cfg.augmentation.use_canonical_alignment,
        )
        test_emb = embed_sequences(
            model,
            x_test,
            device=run_cfg.training.device,
            canonical_align=run_cfg.augmentation.use_canonical_alignment,
        )
        stgcn_dist = embedding_distance_matrix(test_emb, train_emb)
        rep = evaluate_probe_gallery(
            dist_qg=stgcn_dist,
            query_labels=test_players,
            query_groups=test_sessions,
            gallery_labels=train_players,
            gallery_groups=train_sessions,
            query_views=test_views,
            gallery_views=train_views,
            query_shot_ids=test_shots,
            gallery_shot_ids=train_shots,
        )
        return rep, (losses[-1] if losses else float("nan"))

    stgcn_report, final_loss = _run_stgcn(cfg)

    bone_ablation_report = None
    if ablation_paired_bone_norm:
        abl_cfg = deepcopy(cfg)
        abl_cfg.features.normalize_bones = not cfg.features.normalize_bones
        bone_ablation_report, _ = _run_stgcn(abl_cfg)

    audit = run_self_critique(
        ExperimentAuditContext(
            train_sessions=train_sessions,
            test_sessions=test_sessions,
            cross_view_enabled=cfg.evaluation.cross_view,
            dtw_report=dtw_report,
            model_report=stgcn_report,
            bone_length_ablation_run=ablation_paired_bone_norm or cfg.features.normalize_bones,
            use_random_y_rotation=cfg.augmentation.use_random_y_rotation,
            use_canonical_alignment=cfg.augmentation.use_canonical_alignment,
            is_synthetic_demo=is_demo,
            num_players=len(unique_players),
            num_clips=len(player_ids),
        )
    )

    return {
        "dtw_report": dtw_report,
        "stgcn_report": stgcn_report,
        "bone_ablation_report": bone_ablation_report,
        "final_loss": final_loss,
        "audit": audit,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DTW baseline vs ST-GCN benchmark koşucusu.")
    parser.add_argument("--config", type=Path, default=None, help="YAML yapılandırma dosyası")
    parser.add_argument("--keypoints-dir", type=Path, default=None, help=".npz keypoint klasörü")
    parser.add_argument("--metadata", type=Path, default=None, help="metadata.csv dosyası")
    parser.add_argument("--demo", action="store_true", help="Sentetik veriyle boru hattını test et")
    parser.add_argument("--run-ablation", action="store_true", help="Bone-length ablation koş")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch sayısını geçersiz kıl")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs

    res = run_benchmark(
        cfg=cfg,
        keypoints_dir=args.keypoints_dir,
        metadata_csv=args.metadata,
        demo=args.demo,
        ablation_paired_bone_norm=args.run_ablation,
    )
    print("=== DTW Baseline ===", res["dtw_report"])
    print("=== ST-GCN Model ===", res["stgcn_report"])
    if res["bone_ablation_report"] is not None:
        print("=== Bone-Length Ablation ===", res["bone_ablation_report"])
    print("=== Self-Critique ===", res["audit"].to_markdown())


if __name__ == "__main__":
    main()
