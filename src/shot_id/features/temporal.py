"""Controlled frame-index versus timestamp comparisons for ShotLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from shot_id.features.angles import clip_elapsed_ms, resample_time

SAMPLE_COUNT = 64


def compare_series(
    values: np.ndarray,
    t_ms: np.ndarray,
    *,
    fallback_frames: np.ndarray | tuple = (),
) -> dict:
    """Use identical finite input values and change only the interpolation axis."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Karşılaştırma için sonlu, tek kanallı bir seri gerekir.")
    times = clip_elapsed_ms(t_ms, len(values))
    timed = resample_time(values, SAMPLE_COUNT, t_ms=times)
    indexed = resample_time(values, SAMPLE_COUNT)
    fallback = np.asarray(fallback_frames)
    if fallback.size and (
        fallback.ndim != 1
        or fallback.dtype.kind not in "iu"
        or np.any((fallback < 0) | (fallback >= len(times)))
    ):
        raise ValueError("FPS tahmini kare indeksleri geçersiz.")
    # Compare both predictions against the same physical output grid.
    return {
        "sample_ms": np.linspace(0.0, times[-1], SAMPLE_COUNT).tolist(),
        "index_deg": indexed.tolist(),
        "timestamp_deg": timed.tolist(),
        "fallback_ms": times[fallback.astype(int)].tolist(),
        "mean_difference_deg": float(np.mean(np.abs(indexed - timed))),
    }


def measured_times(archive, frames: int) -> np.ndarray:
    """Accept only archives that explicitly mark every timestamp as measured."""
    if "t_ms" not in archive or "fallback_frames" not in archive:
        raise ValueError("t_ms veya zaman kaynağı bilgisi eksik.")
    fallback = np.asarray(archive["fallback_frames"])
    if fallback.shape != (0,) or fallback.dtype.kind not in "iu":
        raise ValueError("FPS tahmini kareler ölçülmüş zaman deneyine alınamaz.")
    return clip_elapsed_ms(archive["t_ms"], frames)


def synthetic_comparison() -> dict:
    """Generate an irregularly sampled elbow curve with known ground truth."""
    times = np.array([0, 40, 90, 140, 205, 280, 320, 350, 465, 600, 775, 890, 1000])

    def elbow(t: np.ndarray) -> np.ndarray:
        return np.interp(t, [0, 280, 600, 1000], [70, 88, 165, 105])

    result = compare_series(elbow(times), times)
    ref = elbow(np.asarray(result["sample_ms"]))
    result.update(
        source="synthetic",
        filled_ms=[],
        reference_deg=ref.tolist(),
        index_mae_deg=float(np.mean(np.abs(np.asarray(result["index_deg"]) - ref))),
        timestamp_mae_deg=float(np.mean(np.abs(np.asarray(result["timestamp_deg"]) - ref))),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(synthetic_comparison(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
