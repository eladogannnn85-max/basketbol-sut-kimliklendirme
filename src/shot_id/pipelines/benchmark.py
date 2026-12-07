"""DTW baseline vs ST-GCN kıyaslama, ablation ve öz-eleştiri (self-critique) denetim koşucusu."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from copy import deepcopy
from pathlib import Path

import numpy as np

from shot_id.agents.self_critique import ExperimentAuditContext, run_self_critique
from shot_id.config import ProjectConfig, load_config
from shot_id.data.augment import rotate_y
from shot_id.data.metadata import load_metadata
from shot_id.data.splits import effective_session_keys, make_session_splits
from shot_id.eval.dtw_baseline import pairwise_dtw_distance, prepare_angle_series
from shot_id.eval.metrics import RetrievalReport, embedding_distance_matrix, evaluate_probe_gallery
from shot_id.eval.search import find_similar_shots
from shot_id.features.angles import prepare_clip
from shot_id.pipelines.train import embed_sequences, train_encoder
from shot_id.pose.extract import flip_landmarks_horizontal
from shot_id.features.temporal import measured_times
from shot_id.pose.review import _demo_clip, write_json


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


def run_benchmark(
    cfg: ProjectConfig,
    keypoints_dir: Path | None = None,
    metadata_csv: Path | None = None,
    demo: bool = False,
    ablation_paired_bone_norm: bool = False,
    *,
    demo_review: bool = False,
    collect_manifest: bool = False,
    time_axis: str = "index",
) -> dict[str, object]:
    """DTW baseline ve ST-GCN modelini probe(test)-gallery(train) protokolünde kıyaslar."""
    cfg.validate()
    if not cfg.evaluation.require_session_split:
        raise ValueError("Bölüm 6 gereği oturum bazlı bölme (`require_session_split=True`) zorunludur.")

    if demo and (keypoints_dir is not None or metadata_csv is not None):
        raise ValueError("Sentetik demo ve gerçek veri girdileri ayrı seçilmelidir.")
    if not demo and (keypoints_dir is None or metadata_csv is None):
        raise ValueError("Gerçek veri için --keypoints-dir ve --metadata gerekir. Sentetik koşu: --demo.")
    if demo_review and not demo:
        raise ValueError("Paylaşıma hazır sentetik inceleme yalnızca --demo ile üretilebilir.")

    if time_axis not in {"index", "timestamp"}:
        raise ValueError("time_axis yalnızca index veya timestamp olabilir.")
    if demo and time_axis == "timestamp":
        raise ValueError("Ölçülmüş zaman benchmark'ı gerçek video kaynaklı keypoint gerektirir.")
    clip_times = []
    if demo:
        worlds, player_ids, session_ids, camera_views, shot_ids = _synthetic_demo_dataset(
            cfg.training.seed
        )
        clip_times = [None] * len(worlds)
        is_demo = True
    else:
        records = load_metadata(metadata_csv)
        worlds = []
        player_ids, session_ids, camera_views, shot_ids = [], [], [], []
        for rec in records:
            npz_path = keypoints_dir / f"{rec.clip_id}.npz"
            with np.load(npz_path) as data:
                world = data["world"]
                try:
                    times = measured_times(data, len(world))
                except ValueError as exc:
                    if time_axis == "timestamp":
                        raise ValueError(f"{rec.clip_id}: {exc}") from exc
                    times = None
            clip_times.append(times)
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

    time_inputs = clip_times if time_axis == "timestamp" else [None] * len(worlds)

    # 1) DTW Baseline (probe=test, gallery=train)
    dtw_train = [prepare_angle_series(worlds[i], cfg, t_ms=time_inputs[i]) for i in train_idx]
    dtw_test = [prepare_angle_series(worlds[i], cfg, t_ms=time_inputs[i]) for i in test_idx]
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

    def _run_stgcn(run_cfg: ProjectConfig) -> tuple[RetrievalReport, float, np.ndarray, np.ndarray]:
        x_train = np.stack(
            [
                prepare_clip(
                    worlds[i],
                    length=run_cfg.features.sequence_length,
                    min_valid_frames=run_cfg.features.min_valid_frames,
                    min_vis=run_cfg.pose.min_visibility,
                    normalize_bones=run_cfg.features.normalize_bones,
                    max_gap_frames=run_cfg.features.max_interp_gap_frames,
                    t_ms=time_inputs[i],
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
                    t_ms=time_inputs[i],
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
        return rep, (losses[-1] if losses else float("nan")), train_emb, test_emb

    stgcn_report, final_loss, gallery_embeddings, query_embeddings = _run_stgcn(cfg)

    bone_ablation_report = None
    if ablation_paired_bone_norm:
        abl_cfg = deepcopy(cfg)
        abl_cfg.features.normalize_bones = not cfg.features.normalize_bones
        bone_ablation_report, _, _, _ = _run_stgcn(abl_cfg)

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

    result = {
        "dtw_report": dtw_report,
        "stgcn_report": stgcn_report,
        "bone_ablation_report": bone_ablation_report,
        "final_loss": final_loss,
        "audit": audit,
        "time_axis": time_axis,
    }
    if collect_manifest:
        digest = hashlib.sha256()
        if not is_demo:
            digest.update(Path(metadata_csv).read_bytes())
        for ids, world, times in zip(zip(player_ids, session_ids, camera_views, shot_ids), worlds, clip_times):
            digest.update(json.dumps(ids).encode())
            digest.update(np.asarray(world, dtype="<f4").tobytes())
            if times is not None:
                digest.update(np.asarray(times, dtype="<f8").tobytes())
        result["manifest"] = {
            "dataset": "Sentetik demo" if is_demo else "Gerçek veri",
            "dataset_kind": "synthetic" if is_demo else "real",
            "dataset_version": digest.hexdigest(),
            "train_session_ids": sorted(set(train_sessions)),
            "test_session_ids": sorted(set(test_sessions)),
            "probe_cameras": sorted(set(test_views or [camera_views[i] for i in test_idx])),
            "gallery_cameras": sorted(set(train_views or [camera_views[i] for i in train_idx])),
        }
    if demo_review:
        # Use the same held-out query and training embeddings as the benchmark.
        clip_ids = [f"{shot}_{view}" for shot, view in zip(shot_ids, camera_views)]
        ref_q = next(
            (q for q, (player, view) in enumerate(zip(test_players, test_views or []))
             if player == test_players[0] and view == "45deg"),
            0,
        )
        ref_idx = int(test_idx[ref_q])
        gallery_mask = np.array([
            train_sessions[i] != test_sessions[ref_q]
            and not (cfg.evaluation.cross_view and camera_views[index] == camera_views[ref_idx])
            and not (train_players[i] == test_players[ref_q] and train_shots[i] == test_shots[ref_q])
            for i, index in enumerate(train_idx)
        ], dtype=bool)
        eligible = train_idx[gallery_mask]
        clip_index = {clip_ids[i]: int(i) for i in eligible}
        matches = find_similar_shots(
            query_embeddings[ref_q],
            gallery_embeddings[gallery_mask],
            [clip_ids[i] for i in eligible],
            [player_ids[i] for i in eligible],
            exclude_player_id=test_players[ref_q],
            top_k=max(1, len(eligible)),
        )
        nearest = {}
        for candidate in matches:
            nearest.setdefault(candidate.player_id, candidate)
        matches = list(nearest.values())[:4]
        selection = [ref_idx, *(clip_index[item.clip_id] for item in matches)]
        result["review"] = {
            "reference_id": clip_ids[ref_idx],
            "method": "ST-GCN / L2",
            "cross_view": cfg.evaluation.cross_view,
            "candidates": [asdict(item) for item in matches],
            "clips": [
                _demo_clip(worlds[i], cfg, clip_ids[i], camera_views[i], player_ids[i])
                for i in selection
            ],
        }
    return result


def _site_report(result: dict, cfg: ProjectConfig, code_ref: str, source_ref: str) -> dict:
    date = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    manifest = result["manifest"]
    time_axis = result.get("time_axis", "index")
    identity = f"{date}|{code_ref}|{manifest['dataset_version']}|{time_axis}"
    run_id = hashlib.sha256(identity.encode()).hexdigest()[:12]
    protocol = {
        **manifest,
        "split": "session_id",
        "time_axis": time_axis,
        "cross_view": cfg.evaluation.cross_view,
        "camera_policy": "pairwise_exclude_same" if cfg.evaluation.cross_view else "all_cameras",
        "canonical_alignment": cfg.augmentation.use_canonical_alignment,
        "random_y_rotation": cfg.augmentation.use_random_y_rotation,
    }
    conditions = [
        ("DTW", None, result["dtw_report"]),
        ("ST-GCN", cfg.features.normalize_bones, result["stgcn_report"]),
    ]
    if result["bone_ablation_report"] is not None:
        conditions.append(("ST-GCN", not cfg.features.normalize_bones, result["bone_ablation_report"]))
    if result["audit"].has_critical or any(
        not np.isfinite([r.rank1, r.map_score, r.chance_level]).all() for _, _, r in conditions
    ):
        raise ValueError("Denetimde kritik sorun veya geçersiz metrik var. Tamamlanmış rapor üretilmedi.")
    environment = {"python": platform.python_version(), **{k: version(k) for k in ("torch", "numpy", "scipy")}}
    code = asdict(cfg)
    del code["features"]["normalize_bones"]
    protocol_hash = hashlib.sha256(json.dumps(
        [protocol, code, code_ref], sort_keys=True
    ).encode()).hexdigest()[:12]

    return {"schema": 1, "runs": [
        {
            **protocol,
            "run_id": f"{run_id}-{model.lower()}-{bones}",
            "run_group": run_id,
            "protocol_id": protocol_hash,
            "status": "completed",
            "date": date,
            "code_ref": code_ref,
            "source_ref": source_ref,
            "model": model,
            "model_version": code_ref,
            "normalize_bones": bones,
            "seed": cfg.training.seed,
            "epochs": cfg.training.epochs if model == "ST-GCN" else None,
            "config": code,
            "environment": environment,
            "query_count": report.num_queries,
            "skipped_query_count": report.num_skipped_queries,
            "num_players": report.num_players,
            "rank1": report.rank1,
            "map": report.map_score,
            "chance_level": report.chance_level,
        }
        for model, bones, report in conditions
    ]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DTW baseline vs ST-GCN benchmark koşucusu.")
    parser.add_argument("--time-axis", choices=["index", "timestamp"], default="index",
                        help="Yeniden örnekleme ekseni. Timestamp doğrulanmış kare zamanı gerektirir.")
    parser.add_argument("--config", type=Path, default=None, help="YAML yapılandırma dosyası")
    parser.add_argument("--keypoints-dir", type=Path, default=None, help=".npz keypoint klasörü")
    parser.add_argument("--metadata", type=Path, default=None, help="metadata.csv dosyası")
    parser.add_argument("--demo", action="store_true", help="Sentetik veriyle boru hattını test et")
    parser.add_argument("--run-ablation", action="store_true", help="Bone-length ablation koş")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch sayısını geçersiz kıl")
    parser.add_argument("--report-json", type=Path, help="Deney koşularını site biçiminde yaz")
    parser.add_argument("--demo-review", type=Path, help="Sentetik şutları ve gerçek embedding sıralamasını yaz")
    parser.add_argument("--code-ref", help="Çalıştırılan kaynak commit")
    parser.add_argument("--source-ref", help="Çalıştırma kaydının denetlenebilir bağlantısı")
    args = parser.parse_args(argv)
    if bool(args.report_json or args.demo_review) and not (args.code_ref and args.source_ref):
        parser.error("Dışa aktarım için --code-ref ve --source-ref gerekli.")
    if args.demo_review and not args.demo:
        parser.error("--demo-review yalnızca --demo ile kullanılabilir.")
    if args.demo and args.time_axis == "timestamp":
        parser.error("--time-axis timestamp gerçek klip gerektirir.")
    if args.demo and (args.keypoints_dir or args.metadata):
        parser.error("--demo gerçek veri seçenekleriyle birlikte kullanılamaz.")
    if not args.demo and not (args.keypoints_dir and args.metadata):
        parser.error("--demo veya birlikte --keypoints-dir ve --metadata kullanın.")

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs

    res = run_benchmark(
        cfg=cfg,
        keypoints_dir=args.keypoints_dir,
        metadata_csv=args.metadata,
        demo=args.demo,
        ablation_paired_bone_norm=args.run_ablation,
        demo_review=args.demo_review is not None,
        collect_manifest=bool(args.report_json or args.demo_review),
        time_axis=args.time_axis,
    )
    print("=== Zaman ekseni ===", res["time_axis"])
    print("=== DTW Baseline ===", res["dtw_report"])
    print("=== ST-GCN Model ===", res["stgcn_report"])
    if res["bone_ablation_report"] is not None:
        print("=== Bone-Length Ablation ===", res["bone_ablation_report"])
    print("=== Self-Critique ===", res["audit"].to_markdown())
    if args.report_json or args.demo_review:
        report = _site_report(res, cfg, args.code_ref, args.source_ref)
        if args.report_json:
            write_json(args.report_json, report)
        if args.demo_review:
            run = report["runs"][1]
            write_json(args.demo_review, {
                **res["review"], "run_id": run["run_id"], "source_ref": args.source_ref,
            })


if __name__ == "__main__":
    main()
