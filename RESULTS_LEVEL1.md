# Level 1 Ground-Truth Validation Results (v6)

- **Script:** `run_level1_v6.py`
- **Raw data:** `level1_v6_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed)
- **Setup:** leak-free (`gain_sign` is never exposed to agents), fixed action-noise vector during `dT_cf` counterfactual swaps, and unpredictable single/double polarity shifts on `ood_unpredictable_shifts`.

## Held-Out OOD Summary (`ood_unpredictable_shifts`)

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.643 `[0.631; 0.654]` | 0.364 `[0.345; 0.381]` | 0.414 `[0.399; 0.430]` | 0.445 `[0.433; 0.459]` | 0.074 `[0.067; 0.081]` | 0.999 | 0.998 |
| `C_pred` | 0.921 `[0.915; 0.927]` | 0.877 `[0.872; 0.883]` | 0.979 `[0.978; 0.979]` | 0.960 `[0.959; 0.961]` | 0.122 `[0.115; 0.130]` | 0.000 | 0.002 |
| `dT_cf` | 0.993 `[0.992; 0.994]` | 0.000 `[0.000; 0.000]` | 0.994 `[0.993; 0.994]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 0.481 | 1.000 |
| `S_track` | 0.831 `[0.817; 0.844]` | 0.784 `[0.768; 0.801]` | 0.550 `[0.540; 0.562]` | 0.565 `[0.555; 0.576]` | 0.495 `[0.488; 0.503]` | 1.000 | 1.000 |

## Verdict
- **`C_pred`:** FAIL (mimics score higher than `adaptive_self_model`).
- **`dT_cf`:** PASS (causal wiring check; `0.000` on `adaptive_ablated`, `mimic_cloned`, and `null_noise`).
- **`S_track` (OOD):** PASS (`0.831` vs `0.550` on `mimic_clock_in_loop` and `0.565` on `mimic_cloned`).
- **Joint criterion (`dT_cf` AND OOD `S_track`):** PASS. Level 1 is complete; Level 2 is future work.
