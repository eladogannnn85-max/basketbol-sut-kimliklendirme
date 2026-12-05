import hashlib
import json

import numpy as np
import pytest

from shot_id.config import load_config
from shot_id.data.spl import compare_trials, convert_trial, load_trial
from shot_id.features.angles import JOINTS, R_WR


def spl_trial(date="2025-12-18", fps=60):
    points = {
        "NOSE": [0, 0, 6],
        "LEFT_SHOULDER": [-1, 0, 5], "RIGHT_SHOULDER": [1, 0, 5],
        "LEFT_ELBOW": [-1, 1, 4], "RIGHT_ELBOW": [1, 1, 4],
        "LEFT_WRIST": [-1, 2, 4.5], "RIGHT_WRIST": [1, 2, 4.5],
        "LEFT_HIP": [-1, 0, 3], "RIGHT_HIP": [1, 0, 3],
        "LEFT_KNEE": [-1, 0.25, 2], "RIGHT_KNEE": [1, 0.25, 2],
        "LEFT_ANKLE": [-1, 0, 0.25], "RIGHT_ANKLE": [1, 0, 0.25],
    }
    return {
        "sampling_rate": fps, "trial_date": date, "participant_id": "P0001", "trial_id": "T0001",
        "tracking": [
            {"frame": i, "time": int(1000 * i / fps), "data": {"player": points.copy()}}
            for i in range(15)
        ],
    }


def convert(raw):
    return convert_trial(json.dumps(raw).encode())


@pytest.mark.parametrize("date,fps", [("2024-08-28", 30), ("2025-12-18", 60)])
def test_named_joint_mapping_units_timestamp_and_provenance(date, fps, tmp_path):
    raw = spl_trial(date, fps)
    raw["tracking"][4]["data"]["player"].pop("RIGHT_WRIST")
    source = json.dumps(raw).encode()
    revision = "1" * 40
    trial = convert_trial(source, revision)
    path = tmp_path / "shot.npz"
    np.savez_compressed(path, **trial)
    trial = load_trial(path)

    world = trial["world"]
    assert world.shape == (15, 33, 4)
    np.testing.assert_allclose(world[0, R_WR, :3], np.array([1, -4.5, 2]) * 0.3048)
    np.testing.assert_array_equal(trial["t_ms"], [frame["time"] for frame in raw["tracking"]])
    assert trial["observed"][0].sum() == len(JOINTS)
    assert not trial["observed"][4, R_WR]
    assert np.isnan(world[4, R_WR, :3]).all() and world[4, R_WR, 3] == 0
    assert trial["shooting_hand"].item() == trial["camera_view"].item() == "unknown"
    assert trial["clip_id"].item() == f"spl_{date}_P0001_T0001"
    assert trial["source_sha256"].item() == hashlib.sha256(source).hexdigest()
    assert f"/blob/{revision}/basketball/freethrow/data/{date}/" in trial["source_url"].item()


def test_rejects_invalid_session_timing_and_malformed_point():
    raw = spl_trial("2024-08-28", 60)
    with pytest.raises(ValueError, match="sampling_rate 30 FPS"):
        convert(raw)
    raw = spl_trial()
    raw["tracking"][1]["time"] = 40
    with pytest.raises(ValueError, match=r"tracking\[1\].time"):
        convert(raw)
    raw = spl_trial()
    raw["tracking"][5]["data"]["player"]["RIGHT_WRIST"] = [1, 2, True]
    with pytest.raises(ValueError, match="RIGHT_WRIST üç XYZ"):
        convert(raw)


def test_missing_joint_reports_name_and_long_gap_reaches_existing_quality_checks():
    raw = spl_trial()
    for frame in raw["tracking"]:
        frame["data"]["player"].pop("RIGHT_WRIST")
    with pytest.raises(ValueError, match="ölçülmemiş çekirdek eklem: RIGHT_WRIST"):
        convert(raw)

    raw = spl_trial()
    for frame in raw["tracking"][1:7]:
        frame["data"]["player"]["RIGHT_WRIST"] = [8, None, 4]
    with pytest.raises(ValueError, match="eksik veri aralığı çok uzun"):
        compare_trials(convert(spl_trial()), convert(raw), load_config())


def test_comparison_keeps_anatomical_sides_separate_and_rejects_mixed_fps():
    raw = spl_trial()
    for frame in raw["tracking"]:
        frame["data"]["player"]["RIGHT_WRIST"] = [2, 1, 5]
    first, second = convert(spl_trial()), convert(raw)
    report = compare_trials(first, second, load_config())
    assert report["reference"]["prepared_skeleton_shape"] == [64, 13, 3]
    assert report["distance_by_side"]["R"] > 0
    assert report["distance_by_side"]["L"] == 0
    assert report["score_kind"] == "distance"

    with pytest.raises(ValueError, match="FPS aynı olmalı"):
        compare_trials(first, convert(spl_trial("2024-08-28", 30)), load_config())


def test_rejects_inconsistent_npz_mask(tmp_path):
    trial = convert(spl_trial())
    trial["observed"][0, R_WR] = False
    path = tmp_path / "bad.npz"
    np.savez(path, **trial)
    with pytest.raises(ValueError, match="NPZ noktaları, maskesi veya zamanları"):
        load_trial(path)
