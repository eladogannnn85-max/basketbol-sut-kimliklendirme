"""Export a local video inspection payload or a reproducible synthetic review."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shot_id.config import ProjectConfig, load_config
from shot_id.features.angles import EDGES, JOINTS, angle_features, clean_series, prepare_clip
from shot_id.features.temporal import compare_series
from shot_id.pose.extract import extract_video_pose, flip_landmarks_horizontal
from shot_id.pose.yolo import COCO17_TO_MEDIAPIPE_CORE, YoloPoseTracker

SCHEMA_VERSION = 1
DEMO_SIZE = (800, 450)
DEMO_FPS = 16


def write_json(path: Path, payload: object) -> None:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def _missing_runs(present: np.ndarray, limit: int | None) -> list[dict]:
    boundaries = np.flatnonzero(np.diff(np.r_[True, present, True]))
    return [
        {"start": int(first), "end": int(stop - 1), "long": limit is not None and stop - first > limit}
        for first, stop in zip(boundaries[::2], boundaries[1::2])
    ]


def _review_clip(
    result: dict, cfg: ProjectConfig, clip_id: str, hand: str, *, synthetic: bool,
) -> dict:
    image = np.asarray(result["img"], dtype=float)
    world = np.asarray(result["world"], dtype=float)
    size = tuple(int(v) for v in result["size"])
    fps = float(result["fps"])
    if image.shape != world.shape or world.ndim != 3 or world.shape[1:] != (33, 4):
        raise ValueError("Pose dizileri aynı (T, 33, 4) biçiminde olmalıdır.")
    if not len(world) or len(size) != 2 or min(size) <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Klip boş veya video boyutu/kare hızı geçersiz.")
    times = np.asarray(result.get("t_ms", np.arange(len(world)) * 1000 / fps), dtype=float)
    if (
        times.shape != (len(world),)
        or not np.isfinite(times).all()
        or abs(times[0]) > 1e-3
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Kare zamanları sıfırdan başlamalı ve kesin artmalıdır.")

    minimum = cfg.pose.min_visibility
    pixels = image[..., [0, 1, 3]]
    scores = pixels[..., 2]
    available = np.isfinite(pixels).all(axis=-1) & (scores >= 0) & (scores <= 1)
    core_present = (available & (pixels[..., 2] >= minimum))[:, JOINTS].all(axis=-1)
    angles = angle_features(world, side=hand, min_vis=minimum)
    canonical = flip_landmarks_horizontal(world) if hand == "L" else world
    processed = None
    quality_error = None
    try:
        processed = prepare_clip(
            canonical,
            length=cfg.features.sequence_length,
            min_valid_frames=cfg.features.min_valid_frames,
            min_vis=minimum,
            normalize_bones=cfg.features.normalize_bones,
            max_gap_frames=cfg.features.max_interp_gap_frames,
        ).round(5).tolist()
    except ValueError as exc:
        quality_error = str(exc)

    has_times = "t_ms" in result
    fallback = np.asarray(
        result.get("fallback_frames", [] if has_times else np.arange(len(world))), dtype=int
    )
    comparison = None
    comparison_error = None
    if has_times and len(times) > 1 and len(set(fallback.tolist())) < len(times) - 1:
        try:
            elbow = clean_series(
                angles[:, :1],
                window=cfg.features.savgol_window,
                poly=cfg.features.savgol_polyorder,
                min_valid_frames=cfg.features.min_valid_frames,
                max_gap_frames=cfg.features.max_interp_gap_frames,
            )[:, 0]
            comparison = compare_series(elbow, times, fallback_frames=fallback)
            comparison.update(
                source="synthetic" if synthetic else "mixed" if fallback.size else "decoded",
                filled_ms=(times[~np.isfinite(angles[:, 0])] - times[0]).tolist(),
            )
        except ValueError as exc:
            comparison_error = str(exc)
    else:
        comparison_error = "Karşılaştırma için en az iki ölçülmüş kare zamanı gerekir."

    return {
        "schema": SCHEMA_VERSION,
        "clip_id": clip_id,
        "kind": "synthetic" if synthetic else "local",
        "shooting_hand": hand,
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "rotation_meta_deg": float(result.get("rotation_meta_deg", 0.0)),
        "coordinate_space": "display_pixels",
        "schema_2d": "synthetic33" if synthetic else "mediapipe33",
        "core_indices": JOINTS,
        "core_edges": EDGES,
        "visibility_threshold": minimum,
        "timing": "synthetic" if synthetic else "decoded_with_fps_fallback",
        "fallback_frames": fallback.tolist(),
        "time_comparison": comparison,
        "time_comparison_error": comparison_error,
        "quality": {
            "visible_core_frames": int(core_present.sum()),
            "max_gap_frames": cfg.features.max_interp_gap_frames,
            "missing_runs": _missing_runs(core_present, cfg.features.max_interp_gap_frames),
            "processed_error": quality_error,
        },
        "processed": processed,
        "frames": [
            {
                "index": i,
                "t_ms": round(times[i], 6),
                "points": [
                    point.round(3).tolist() if valid else None
                    for point, valid in zip(pixels[i], available[i])
                ],
                "angles": [round(float(a), 2) if np.isfinite(a) else None for a in angles[i]],
            }
            for i in range(len(world))
        ],
    }


def _file_sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _stream_hash(file)


def _stream_hash(file) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _same_subject(
    mp_points: list, yolo_frame: dict, mp_threshold: float, yolo_threshold: float,
) -> bool | None:
    if yolo_frame["status"] != "tracked" or yolo_frame["box"] is None:
        return None
    yolo_points = yolo_frame["points"]
    distances = [
        float(np.linalg.norm(np.array(a[:2]) - b[:2]))
        for a, b in (
            (mp_points[mp_index], yolo_points[coco_index])
            for mp_index, coco_index in zip(JOINTS[1:], COCO17_TO_MEDIAPIPE_CORE[1:])
        )
        if a is not None and b is not None and a[2] >= mp_threshold and b[2] >= yolo_threshold
    ]
    x1, y1, x2, y2 = yolo_frame["box"]
    size = float(np.hypot(x2 - x1, y2 - y1))
    return bool(np.median(distances) <= 0.2 * size) if len(distances) >= 4 and size > 0 else None


def _demo_clip(world: np.ndarray, cfg: ProjectConfig, clip_id: str, camera: str, player: str) -> dict:
    width, height = DEMO_SIZE
    img = np.full_like(world, np.nan)
    img[:, JOINTS, 0] = width / 2 + (world[:, JOINTS, 0] + 0.24 * world[:, JOINTS, 2]) * 156
    img[:, JOINTS, 1] = height * 0.58 + world[:, JOINTS, 1] * 156
    img[:, JOINTS, 3] = world[:, JOINTS, 3]
    clip = _review_clip(
        {"img": img, "world": world, "size": DEMO_SIZE,
         "fps": DEMO_FPS, "t_ms": np.arange(len(world)) * 1000 / DEMO_FPS},
        cfg, clip_id, "R", synthetic=True,
    )
    return {**clip, "camera": camera, "player": player}


def export_video(args: argparse.Namespace, cfg: ProjectConfig) -> dict:
    tracker = YoloPoseTracker(args.yolo_model, args.track_id) if args.yolo_model else None
    with TemporaryDirectory() as scratch:
        result = extract_video_pose(
            args.video,
            args.pose_npz or Path(scratch) / "pose.npz",
            complexity=cfg.pose.model_complexity,
            min_detection_confidence=cfg.pose.min_detection_confidence,
            min_tracking_confidence=cfg.pose.min_tracking_confidence,
            model_asset_path=args.model_asset,
            frame_observer=tracker,
        )
    payload = _review_clip(result, cfg, args.clip_id, args.shooting_hand, synthetic=False)
    payload["video_sha256"] = _file_sha(args.video)
    payload["models"] = {
        "mediapipe": {
            "api": result["pose_api"], "version": result["mediapipe_version"],
            "weights_sha256": (
                _file_sha(args.model_asset) if result["pose_api"] == "tasks" else None
            ),
            "legacy_complexity": cfg.pose.model_complexity if result["pose_api"] == "solutions" else None,
        }
    }
    if tracker is not None:
        payload["models"]["yolo"] = {
            "version": tracker.version, "weights_sha256": _file_sha(args.yolo_model),
            "schema": "coco17", "core_indices": COCO17_TO_MEDIAPIPE_CORE,
            "threshold": args.yolo_threshold, "track_id": tracker.selected_id,
            "seen_track_ids": sorted(tracker.seen_ids),
        }
        for first, second in zip(payload["frames"], tracker.frames, strict=True):
            first["yolo"] = {
                **second,
                "same_subject": _same_subject(
                    first["points"], second, cfg.pose.min_visibility, args.yolo_threshold
                ),
            }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--shooting-hand", choices=["R", "L"], required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-asset", type=Path)
    parser.add_argument("--pose-npz", type=Path)
    parser.add_argument("--yolo-model", type=Path)
    parser.add_argument("--track-id", type=int)
    parser.add_argument("--yolo-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.clip_id):
        parser.error("--clip-id anonim bir klip kodu olmalıdır.")
    if not 0 <= args.yolo_threshold <= 1:
        parser.error("--yolo-threshold [0, 1] aralığında olmalıdır.")
    if args.track_id is not None and (not args.yolo_model or args.track_id < 0):
        parser.error("--track-id için bir --yolo-model ve negatif olmayan takip numarası gerekir.")
    if len({p.resolve() for p in (args.video, args.output, args.pose_npz) if p is not None}) != (
        3 if args.pose_npz is not None else 2
    ):
        parser.error("Video, JSON ve NPZ yolları farklı olmalıdır.")
    if args.output.suffix.lower() != ".json" or (args.pose_npz and args.pose_npz.suffix != ".npz"):
        parser.error("Çıktı uzantıları .json ve isteğe bağlı .npz olmalıdır.")
    try:
        write_json(args.output, export_video(args, load_config(args.config)))
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"Klip dışa aktarılamadı: {exc}\n")


if __name__ == "__main__":
    main()
