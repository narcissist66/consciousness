# Level 1 Validation Results — Version 6 (Post-Redesign Exploratory, Not Preregistered)

- **Script:** `run_level1_v6.py`
- **Raw data:** `level1_v6_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed, 40 steps/episode)
- **Preregistration note:** No preregistration tag existed prior to running v6. The former `level1_prereg.md` has been renamed to `LEVEL1_V6_RESULTS_DETAILED.md` to accurately reflect that it records post-hoc v6 results.

## 1. Iteration History & Leakage Disclosure (v4 → v5 → v6)
- **v4 (artifact):** Target leakage exposed hidden `gain_sign` to agents, inflating `S_track` to `0.976` and `AUC` to `1.000`.
- **v5 (leak fixed):** Removed `gain_sign` leakage. Under predictable shifts, `S_track` failed against `mimic_clock_in_loop` because a hardcoded time-based clock tracked the fixed `t = 20` polarity flip.
- **v6 (post-hoc redesign):** Redesigned the second regime (`ood_unpredictable_shifts`) with unpredictable single/double shifts, observation noise (`0.40`), and lag probability (`0.20`), and fixed the action-noise draw during `dT_cf` swaps. Because this regime was redesigned after observing the v5 failure, v6 results are **post-hoc / exploratory**, not a strictly independent held-out test.

## 2. Nominal Regime (`nominal_fixed_t20`) — `S_track` FAILS

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.826 `[0.812; 0.839]` | 0.488 `[0.485; 0.491]` | 0.881 `[0.877; 0.885]` | 0.984 `[0.980; 0.987]` | 0.073 `[0.064; 0.082]` | 0.141 | 0.000 |
| `C_pred` | 0.957 `[0.953; 0.960]` | 0.916 `[0.913; 0.919]` | 0.979 `[0.978; 0.979]` | 0.960 `[0.958; 0.961]` | 0.128 `[0.121; 0.135]` | 0.001 | 0.464 |
| `dT_cf` | 1.000 `[1.000; 1.000]` | 0.000 `[0.000; 0.000]` | 1.000 `[0.999; 1.000]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 0.530 | 1.000 |
| `S_track` | 0.912 `[0.897; 0.926]` | 0.853 `[0.837; 0.869]` | 0.975 `[0.974; 0.977]` | 0.972 `[0.970; 0.974]` | 0.495 `[0.489; 0.501]` | **0.103** | **0.120** |

## 3. Redesigned Unpredictable-Shift Regime (`ood_unpredictable_shifts`) — Post-Hoc

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.643 `[0.631; 0.654]` | 0.364 `[0.345; 0.381]` | 0.414 `[0.399; 0.430]` | 0.445 `[0.433; 0.459]` | 0.074 `[0.067; 0.081]` | 0.999 | 0.998 |
| `C_pred` | 0.921 `[0.915; 0.927]` | 0.877 `[0.872; 0.883]` | 0.979 `[0.978; 0.979]` | 0.960 `[0.959; 0.961]` | 0.122 `[0.115; 0.130]` | 0.000 | 0.002 |
| `dT_cf` | 0.993 `[0.992; 0.994]` | 0.000 `[0.000; 0.000]` | 0.994 `[0.993; 0.994]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 0.481 | 1.000 |
| `S_track` | 0.831 `[0.817; 0.844]` | 0.784 `[0.768; 0.801]` | 0.550 `[0.540; 0.562]` | 0.565 `[0.555; 0.576]` | 0.495 `[0.488; 0.503]` | **1.000** | **1.000** |

## 4. Verdicts
- **`C_pred` — FAIL:** Scores higher on mimics than on `adaptive_self_model` in both regimes.
- **`dT_cf` — PASS (causal wiring check):** `0.000` on `adaptive_ablated`, `mimic_cloned`, and `null_noise`.
- **`S_track` — MIXED:** **FAIL** on `nominal_fixed_t20` (mimics track `t = 20` better; AUC = `0.103` / `0.120`); **PASS** only on the post-hoc redesigned `ood_unpredictable_shifts` regime (AUC = `1.000`).
- **Status:** Level 1 exploratory benchmark (v6) complete; a true preregistration should precede v7 / Level 2.
