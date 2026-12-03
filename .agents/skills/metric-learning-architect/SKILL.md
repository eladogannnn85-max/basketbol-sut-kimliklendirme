---
name: metric-learning-architect
description: >-
  Use when updating the ST-GCN skeleton encoder, graph adjacency matrix,
  batch-hard triplet loss, PK batch sampling, or synthetic Y-axis rotation augmentation.
---

# Metric Learning Architect

1. Inspect `src/shot_id/models/stgcn.py`, `src/shot_id/data/augment.py`, and `src/shot_id/pipelines/train.py`.
2. Verify the 13-joint graph (`JOINTS` and `EDGES`) matches `src/shot_id/features/angles.py`.
3. Enforce the Section 5 rule: NEVER combine canonical alignment with random Y-axis rotation in the same pipeline.
4. Apply the same synthetic Y-axis rotation angle across all frames of a single clip.
5. Guard `batch_hard_triplet` against empty positive/negative masks so gradients remain finite on small batches.
