from types import SimpleNamespace

import numpy as np
import pytest

from shot_id.config import ProjectConfig
from shot_id.pipelines.benchmark import _synthetic_demo_dataset, run_benchmark
from shot_id.pose.extract import _read_timed_frames
from shot_id.pose.review import _missing_runs, _review_clip, _same_subject


def test_timed_decode_uses_variable_pts_and_marks_fallback():
    class Capture:
        i = -1
        times = [40.0, 73.0, 73.0, 181.0]

        def read(self):
            self.i += 1
            return self.i < len(self.times), np.zeros((192, 108, 3))

        def get(self, _prop):
            return self.times[self.i]

    clock, fallback, observed = [], [], []
    rows = list(_read_timed_frames(
        SimpleNamespace(CAP_PROP_POS_MSEC=0), Capture(), 25, (108, 192), clock, fallback,
        lambda frame, timestamp: observed.append((frame.shape, timestamp)),
    ))
    assert [t for _, t in rows] == clock == [0.0, 33.0, 73.0, 141.0]
    assert fallback == [2]
    assert [t for _, t in observed] == clock


def test_review_uses_null_for_visibility_loss_and_gaps_keep_source_frame_count():
    cfg = ProjectConfig()
    raw = _synthetic_demo_dataset()[0][0]
    raw[10:17, 14] = np.nan
    raw[3:5, 28, 3] = 0.1
    payload = _review_clip(
        {"img": raw, "world": raw, "size": (108, 192), "fps": 25},
        cfg, "P01_demo", "R", synthetic=False,
    )
    assert payload["frames"][11]["points"][14] is None
    assert payload["frames"][11]["angles"][0] is None
    assert payload["frames"][17]["t_ms"] == 680.0
    assert payload["processed"] is None and payload["quality"]["processed_error"]
    assert payload["quality"]["missing_runs"] == [
        {"start": 3, "end": 4, "long": False},
        {"start": 10, "end": 16, "long": True},
    ]
    assert _missing_runs(np.array([False, False]), 1) == [{"start": 0, "end": 1, "long": True}]


def test_dual_pose_flags_selected_box_if_common_joints_disagree():
    mp = [[50, 50, 0.9]] * 33
    yolo = {"box": [0, 0, 100, 100], "status": "tracked", "points": [[52, 49, 0.9]] * 17}
    assert _same_subject(mp, yolo, 0.5, 0.8) is True
    yolo["points"] = [[95, 95, 0.9]] * 17
    assert _same_subject(mp, yolo, 0.5, 0.8) is False
    yolo["points"] = [[52, 49, 0.7]] * 17
    assert _same_subject(mp, yolo, 0.5, 0.8) is None


def test_missing_real_input_does_not_start_synthetic_benchmark(tmp_path):
    with pytest.raises(ValueError, match="Gerçek veri"):
        run_benchmark(ProjectConfig(), keypoints_dir=tmp_path)
    with pytest.raises(ValueError, match="ayrı"):
        run_benchmark(ProjectConfig(), demo=True, keypoints_dir=tmp_path)
