---
name: self-critique-reviewer
description: >-
  Mandatory post-update reviewer skill. Use after any code, model, pipeline, or config
  update to critique scientific validity, data leakage, shortcut learning, edge cases,
  code duplication, and update docs/critiques/SELF_CRITIQUE_LOG.md.
---

# Self-Critique Reviewer

After every system update:
1. Review changed modules for:
   - Data leakage (session overlap, same-shot cross-view leakage)
   - Shortcut learning (missing bone-length normalization ablation)
   - Contradictory augmentations (canonical alignment + random rotation)
   - Edge cases (empty frames, all-NaN landmarks, single-session player, short sequences)
   - Code duplication or unverified claims
   - KVKK / raw-video exclusion in `.gitignore`
2. Run `src/shot_id/agents/self_critique.py` checks (and `pytest` when Python is available).
3. Record concrete findings, severity (`CRITICAL` / `WARNING` / `INFO`), and corrective actions in `docs/critiques/SELF_CRITIQUE_LOG.md`.
4. Fix any `CRITICAL` issues before finalizing or pushing updates.
