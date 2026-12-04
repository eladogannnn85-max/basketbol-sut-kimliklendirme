"""MediaPipe Pose (legacy solutions veya Tasks PoseLandmarker) ile 33 eklem çıkarır."""

from __future__ import annotations

import argparse
import importlib
import math
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np

NUM_MEDIAPIPE_LANDMARKS = 33

# Sol <-> Sağ MediaPipe eklem çiftleri (yatay ayna çevirme için)
_LEFT_RIGHT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4), (2, 5), (3, 6),       # gözler
    (7, 8),                       # kulaklar
    (9, 10),                      # ağız
    (11, 12),                     # omuz
    (13, 14),                     # dirsek
    (15, 16),                     # bilek
    (17, 18), (19, 20), (21, 22), # el noktaları
    (23, 24),                     # kalça
    (25, 26),                     # diz
    (27, 28),                     # ayak bileği
    (29, 30),                     # topuk
    (31, 32),                     # ayak ucu
)


def flip_landmarks_horizontal(
    kp: np.ndarray,
    axis: int = 0,
    image_width: float | None = None,
) -> np.ndarray:
    """Sol/sağ elli oyuncu hizalaması için iskeleti yatay eksende aynalar."""
    if kp.ndim not in (2, 3) or kp.shape[-2:] != (NUM_MEDIAPIPE_LANDMARKS, 4):
        raise ValueError(f"(T, 33, 4) veya (33, 4) bekleniyor, gelen: {kp.shape}")

    flipped = kp.copy()
    if image_width is not None:
        flipped[..., axis] = float(image_width) - flipped[..., axis]
    else:
        flipped[..., axis] = -flipped[..., axis]

    for left_idx, right_idx in _LEFT_RIGHT_PAIRS:
        tmp = flipped[..., left_idx, :].copy()
        flipped[..., left_idx, :] = flipped[..., right_idx, :]
        flipped[..., right_idx, :] = tmp
    return flipped


def _landmarks_to_array(
    landmarks: Iterable,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    return np.array(
        [
            [
                lm.x * scale_x,
                lm.y * scale_y,
                lm.z * scale_x,
                float(lm.visibility if lm.visibility is not None else 1.0),
            ]
            for lm in landmarks
        ],
        dtype=np.float32,
    )


def _select_pose_api(mp) -> str | None:
    """Return the Pose API that can actually be imported from this MediaPipe build."""
    if getattr(getattr(mp, "solutions", None), "pose", None) is not None:
        return "solutions"
    try:
        tasks = importlib.import_module("mediapipe.tasks.python")
        vision = importlib.import_module("mediapipe.tasks.python.vision")
    except (ImportError, AttributeError):
        return None
    required = ("BaseOptions",)
    vision_required = ("PoseLandmarker", "PoseLandmarkerOptions", "RunningMode")
    if not all(hasattr(tasks, name) for name in required):
        return None
    if not all(hasattr(vision, name) for name in vision_required):
        return None
    return "tasks"


def _extract_with_solutions(
    cv2,
    mp,
    cap,
    width: int,
    height: int,
    complexity: int,
    min_detection_confidence: float,
    min_tracking_confidence: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    img_all: list[np.ndarray] = []
    world_all: list[np.ndarray] = []
    nan_frame = np.full((NUM_MEDIAPIPE_LANDMARKS, 4), np.nan, dtype=np.float32)

    with mp.solutions.pose.Pose(
        model_complexity=complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks is None or res.pose_world_landmarks is None:
                img_all.append(nan_frame.copy())
                world_all.append(nan_frame.copy())
                continue
            img_all.append(_landmarks_to_array(res.pose_landmarks.landmark, float(width), float(height)))
            world_all.append(_landmarks_to_array(res.pose_world_landmarks.landmark))
    return img_all, world_all


def _extract_with_tasks(
    cv2,
    mp,
    cap,
    fps: float,
    width: int,
    height: int,
    model_asset_path: str | Path | None,
    min_detection_confidence: float,
    min_tracking_confidence: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if model_asset_path is None:
        raise ValueError(
            "Kurulu MediaPipe sürümü Tasks API kullanıyor (`mp.solutions.pose` yok). "
            "`pose_landmarker_*.task` model dosyası yolunu `--model-asset` ile verin."
        )
    asset_path = Path(model_asset_path)
    if not asset_path.is_file():
        raise FileNotFoundError(f"PoseLandmarker model dosyası bulunamadı: {asset_path}")

    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        RunningMode,
    )

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(asset_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    img_all: list[np.ndarray] = []
    world_all: list[np.ndarray] = []
    nan_frame = np.full((NUM_MEDIAPIPE_LANDMARKS, 4), np.nan, dtype=np.float32)
    frame_idx = 0

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = round((frame_idx * 1000.0) / fps)
            frame_idx += 1

            res = landmarker.detect_for_video(mp_image, timestamp_ms)
            if not res.pose_landmarks or not res.pose_world_landmarks:
                img_all.append(nan_frame.copy())
                world_all.append(nan_frame.copy())
                continue
            img_all.append(_landmarks_to_array(res.pose_landmarks[0], float(width), float(height)))
            world_all.append(_landmarks_to_array(res.pose_world_landmarks[0]))

    return img_all, world_all


def extract_video_pose(
    video_path: str | Path,
    out_path: str | Path,
    complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    model_asset_path: str | Path | None = None,
) -> dict[str, np.ndarray | float]:
    """Videodan her karenin 33 eklem noktasını çıkarıp sıkıştırılmış .npz kaydeder."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise ImportError(
            "OpenCV ve MediaPipe gereklidir: pip install opencv-python mediapipe"
        ) from exc

    video_path = Path(video_path)
    out_path = Path(out_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Video açılamadı: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f"Geçersiz video boyutu ({width}x{height}): {video_path}")
    if not math.isfinite(fps) or fps <= 0.0:
        warnings.warn(f"Video FPS okunamadı ({fps}); varsayılan 30.0 kullanılıyor.", RuntimeWarning)
        fps = 30.0

    try:
        pose_api = _select_pose_api(mp)
        if pose_api == "solutions":
            img_all, world_all = _extract_with_solutions(
                cv2,
                mp,
                cap,
                width,
                height,
                complexity,
                min_detection_confidence,
                min_tracking_confidence,
            )
        elif pose_api == "tasks":
            img_all, world_all = _extract_with_tasks(
                cv2,
                mp,
                cap,
                fps,
                width,
                height,
                model_asset_path,
                min_detection_confidence,
                min_tracking_confidence,
            )
        else:
            raise RuntimeError("Desteklenen MediaPipe Pose API bulunamadı.")
    finally:
        cap.release()

    if not img_all:
        raise ValueError(f"Videodan hiç kare okunamadı: {video_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_arr = np.stack(img_all)
    world_arr = np.stack(world_all)
    size_arr = np.array([width, height], dtype=np.int32)

    np.savez_compressed(
        out_path,
        img=img_arr,
        world=world_arr,
        fps=np.float32(fps),
        size=size_arr,
    )
    return {"img": img_arr, "world": world_arr, "fps": fps, "size": size_arr}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Basketbol şut videosundan MediaPipe pose (.npz) çıkarır."
    )
    parser.add_argument("video_path", type=Path, help="Girdi video dosyası")
    parser.add_argument("out_path", type=Path, help="Çıktı .npz dosyası")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument(
        "--model-asset",
        type=Path,
        default=None,
        help="MediaPipe Tasks API için pose_landmarker_*.task dosya yolu",
    )
    args = parser.parse_args(argv)
    result = extract_video_pose(
        args.video_path,
        args.out_path,
        complexity=args.complexity,
        model_asset_path=args.model_asset,
    )
    print(
        f"Kaydedildi: {args.out_path} | kare: {len(result['img'])} | "
        f"fps: {float(result['fps']):.1f}"
    )


if __name__ == "__main__":
    main()
