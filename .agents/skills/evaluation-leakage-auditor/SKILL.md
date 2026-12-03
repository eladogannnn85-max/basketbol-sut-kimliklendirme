---
name: evaluation-leakage-auditor
description: >-
  Use when evaluating retrieval models, running DTW baselines, checking cross-view splits,
  computing Rank-1/mAP, or calibrating similarity percentile scores.
---

# Evaluation & Leakage Auditor

1. Enforce session-based splitting (`src/shot_id/data/splits.py`) — never split by individual clips.
2. In cross-view evaluation (`evaluate_retrieval`), mask out both same-session and same-view gallery samples.
3. Always report `chance_level` (`1 / num_players`) alongside Rank-1 and mAP.
4. Always run the DTW baseline (`src/shot_id/eval/dtw_baseline.py`) on the exact same protocol before claiming deep-model gains.
5. When outputting calibrated similarity percentiles (`calibrate_similarity_score`), include the disclaimer that it measures kinematic signature calibration, not player skill.
