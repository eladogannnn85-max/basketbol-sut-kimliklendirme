import unittest

import numpy as np

from shot_id.config import ProjectConfig
from shot_id.features.angles import prepare_clip, resample_time
from shot_id.features.temporal import compare_series, measured_times, synthetic_comparison
from shot_id.pose.review import _review_clip


class TemporalResamplingTests(unittest.TestCase):
    @staticmethod
    def clip(times, fallback=()):
        n = len(times)
        world = np.ones((n, 33, 4), dtype=np.float32)
        world[:, :, :3] = 0
        world[:, 11, :3] = [-0.5, -1, 0]
        world[:, 12, :3] = [0.5, -1, 0]
        world[:, 14, :3] = [1.0, -1, 0]
        world[:, 16, 0] = np.linspace(1.2, 1.8, n)
        world[:, 16, 1] = np.linspace(-1.6, -0.4, n)
        return {
            "img": world.copy(), "world": world, "size": (800, 450), "fps": 30,
            "t_ms": np.asarray(times), "fallback_frames": np.asarray(fallback, dtype=int),
        }

    def test_uniform_timestamps_preserve_legacy_output_and_shape(self):
        times = np.arange(12) * 25.0
        world = self.clip(times)["world"]
        indexed = prepare_clip(world)
        timed = prepare_clip(world, t_ms=times)
        self.assertEqual(timed.shape, (64, 13, 3))
        self.assertEqual(timed.dtype, np.float32)
        np.testing.assert_allclose(timed, indexed, atol=1e-7)
        irregular = times.copy()
        irregular[4] += 12.0
        self.assertFalse(np.allclose(prepare_clip(world, t_ms=irregular), indexed))

    def test_synthetic_reconstruction_changes_only_sampling_axis(self):
        demo = synthetic_comparison()
        self.assertEqual(len(demo["sample_ms"]), 64)
        self.assertGreater(demo["index_mae_deg"], 10)
        self.assertLess(demo["timestamp_mae_deg"], 1e-10)

    def test_invalid_timestamps_and_unknown_provenance(self):
        for bad in ([0, 0, 30], [0, 40, 30], [0, np.nan, 30], [0, 20]):
            with self.assertRaisesRegex(ValueError, "t_ms"):
                resample_time(np.arange(3.0), t_ms=bad)
        data = {"t_ms": np.arange(3.0)}
        with self.assertRaisesRegex(ValueError, "eksik"):
            measured_times(data, 3)
        data["fallback_frames"] = np.array([2])
        with self.assertRaisesRegex(ValueError, "FPS"):
            measured_times(data, 3)
        data["fallback_frames"] = np.array([], dtype=int)
        np.testing.assert_array_equal(measured_times(data, 3), data["t_ms"])
        with self.assertRaisesRegex(ValueError, "indeksleri"):
            compare_series(np.arange(3.0), data["t_ms"], fallback_frames=[3])

    def test_review_distinguishes_measured_mixed_and_missing_timing(self):
        times = np.arange(12) * 40.0
        clip = self.clip(times)
        clip["world"][3, 16, 3] = 0.1
        report = _review_clip(clip, ProjectConfig(), "P01", "R", synthetic=False)
        self.assertEqual(report["time_comparison"]["source"], "decoded")
        self.assertEqual(report["time_comparison"]["filled_ms"], [120.0])
        clip["fallback_frames"] = np.array([7])
        report = _review_clip(clip, ProjectConfig(), "P01", "R", synthetic=False)
        self.assertEqual(report["time_comparison"]["source"], "mixed")
        self.assertEqual(report["time_comparison"]["fallback_ms"], [280.0])
        clip["fallback_frames"] = np.arange(1, 12)
        report = _review_clip(clip, ProjectConfig(), "P01", "R", synthetic=False)
        self.assertIsNone(report["time_comparison"])
        del clip["t_ms"]
        report = _review_clip(clip, ProjectConfig(), "P01", "R", synthetic=False)
        self.assertIsNone(report["time_comparison"])

    def test_review_does_not_fill_long_angle_gaps(self):
        clip = self.clip(np.arange(16) * 40.0)
        clip["world"][4:10, 16, 3] = 0.1
        report = _review_clip(clip, ProjectConfig(), "P01", "R", synthetic=False)
        self.assertIsNone(report["time_comparison"])
        self.assertIn("çok uzun", report["time_comparison_error"])


if __name__ == "__main__":
    unittest.main()
