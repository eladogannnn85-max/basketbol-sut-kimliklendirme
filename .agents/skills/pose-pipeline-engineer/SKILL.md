---
name: pose-pipeline-engineer
description: >-
  Use when modifying MediaPipe pose extraction, landmark visibility filtering,
  joint angle trajectories, Savitzky-Golay smoothing, or bone-length normalization.
---

# Pose Pipeline Engineer

1. Inspect `src/shot_id/pose/extract.py` and `src/shot_id/features/angles.py`.
2. Ensure MediaPipe API compatibility (`mp.solutions.pose` vs Tasks API) is explicitly checked.
3. Preserve aspect ratio when scaling `img` landmarks (`x * w`, `y * h`, `z * w`).
4. Filter low-visibility landmarks (`visibility < min_visibility`) before computing angles and interpolate short NaN gaps safely.
5. Support left/right shooting-hand canonical mirroring via `flip_landmarks_horizontal`.
6. Keep `normalize_bone_lengths` isolated and toggleable for shortcut-learning ablation.
