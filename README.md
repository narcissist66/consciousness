# Emergent Behavior & Self-Modeling Audit (5×5 Grid)

## Status: Open Iterative Audit (Level 1 v3 Reproducible)

> **Transparency note:** Prior summaries (`v2`) lacked public code/logs and used a commit history that could not verify pre-registration before running OOD tests. This repository now publishes the full executable script (`run_level1_v3.py`), raw per-seed logs (`level1_v3_results.json`), and exact metric definitions. No claim of prior OSF/Git pre-registration is made for `v1–v3`; `v3` should be read as an iterative methodological audit.

### Exact Metric Definitions (see `run_level1_v3.py`)
- **`task_score`**: `min(1.0, food_collected / 10.0)` — strictly bounded in `[0, 1]`.
- **`C_pred`**: `|corr(self_state_t, meta_pred_t)|` over an episode. Measures correlation between an internal state and its predictor.
- **`I_part`**: `max(0, |corr(self_state_t, action_t)| - |corr(shuffled_meta_pred_t, action_t)|)`.
- **`dT_cf`**: Fraction of steps where counterfactually flipping `self_state` *inside the decision loop* changes the chosen action.

### Reproduce
```bash
python3 run_level1_v3.py
