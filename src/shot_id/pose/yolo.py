"""Optional, local COCO-17 pose tracking in image pixels."""

from importlib.metadata import version
from pathlib import Path

import numpy as np

COCO17_TO_MEDIAPIPE_CORE = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


class YoloPoseTracker:
    def __init__(self, weights: Path, track_id: int | None = None) -> None:
        if not weights.is_file():
            raise FileNotFoundError("Yerel YOLO-Pose ağırlık dosyası bulunamadı.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("YOLO-Pose için pip install -e '.[pose-yolo]' kullanın.") from exc
        self.model = YOLO(str(weights), task="pose")
        self.version = version("ultralytics")
        self.selected_id = track_id
        self.frames: list[dict] = []
        self.seen_ids: set[int] = set()

    def __call__(self, bgr: np.ndarray, _timestamp_ms: float) -> None:
        result = self.model.track(bgr, persist=True, verbose=False)[0]
        boxes = result.boxes
        kpts = result.keypoints
        frame = {"points": None, "box": None, "status": "missing"}
        self.frames.append(frame)
        if boxes is None or kpts is None or boxes.id is None:
            return
        ids = [int(value) for value in boxes.id.detach().cpu().tolist()]
        self.seen_ids.update(ids)
        if self.selected_id is None and len(ids) == 1:
            self.selected_id = ids[0]
        if self.selected_id not in ids:
            frame["status"] = "select_track" if self.selected_id is None and ids else "missing"
            return

        index = ids.index(self.selected_id)
        points = kpts.data[index].detach().cpu().numpy()
        if points.shape != (17, 3):
            raise ValueError("YOLO-Pose çıktısı COCO-17 x/y/güven şemasına uymuyor.")
        box = boxes.xyxy[index].detach().cpu().numpy()
        if np.isfinite(box).all():
            frame["box"] = box.tolist()
        frame["points"] = [
            point.tolist() if np.isfinite(point).all() else None for point in points
        ]
        frame["status"] = "tracked"
