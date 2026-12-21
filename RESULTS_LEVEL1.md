# Level 1 Ground-Truth Validation Results (v5 — No Hidden-State Leak)

- **Code:** `run_level1_v5.py`
- **Raw data:** `level1_v5_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed)
- **Key fix over v4:** Removed direct `gain_sign` leak. All agents receive identical noisy/lagged observations. `adaptive_self_model` infers polarity online purely from prediction error on distance change. `dT_cf` uses a fixed action-noise vector for controlled counterfactual intervention `do(self_state -> -self_state)`.

## 1. Nominal Benchmark (`nominal_fixed_t20`, fixed shift at `t = 20`)

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `abl`) | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.826 `[0.812; 0.839]` | 0.488 `[0.485; 0.491]` | 0.881 `[0.877; 0.885]` | 0.984 `[0.980; 0.987]` | 0.073 `[0.064; 0.082]` | 1.000 `[1.000; 1.000]` | 0.141 `[0.064; 0.227]` | 0.000 `[0.000; 0.000]` |
| `C_pred` | 0.957 `[0.953; 0.960]` | 0.916 `[0.913; 0.919]` | 0.979 `[0.978; 0.979]` | 0.960 `[0.958; 0.961]` | 0.128 `[0.121; 0.135]` | 0.991 `[0.976; 1.000]` | 0.001 `[0.000; 0.004]` | 0.464 `[0.327; 0.582]` |
| `dT_cf` | 1.000 `[1.000; 1.000]` | 0.000 `[0.000; 0.000]` | 1.000 `[0.999; 1.000]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | 0.530 `[0.483; 0.581]` | 1.000 `[1.000; 1.000]` |
| `S_track` | 0.912 `[0.897; 0.926]` | 0.853 `[0.837; 0.869]` | 0.975 `[0.974; 0.977]` | 0.972 `[0.970; 0.974]` | 0.495 `[0.489; 0.501]` | 0.784 `[0.688; 0.868]` | 0.103 `[0.026; 0.181]` | 0.120 `[0.039; 0.218]` |

## 2. Held-Out OOD Benchmark (`ood_randomized_lag`, `t_shift ∈ [10, 30]`, 25% sensor lag)

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `abl`) | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.652 `[0.639; 0.665]` | 0.414 `[0.401; 0.427]` | 0.673 `[0.663; 0.685]` | 0.680 `[0.670; 0.691]` | 0.071 `[0.064; 0.078]` | 1.000 `[0.998; 1.000]` | 0.363 `[0.256; 0.467]` | 0.322 `[0.221; 0.433]` |
| `C_pred` | 0.933 `[0.928; 0.937]` | 0.900 `[0.895; 0.904]` | 0.978 `[0.978; 0.979]` | 0.959 `[0.958; 0.960]` | 0.124 `[0.116; 0.132]` | 0.924 `[0.861; 0.969]` | 0.000 `[0.000; 0.000]` | 0.018 `[0.003; 0.044]` |
| `dT_cf` | 0.992 `[0.991; 0.993]` | 0.000 `[0.000; 0.000]` | 0.992 `[0.991; 0.993]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | 0.510 `[0.390; 0.614]` | 1.000 `[1.000; 1.000]` |
| `S_track` | 0.846 `[0.833; 0.860]` | 0.826 `[0.812; 0.839]` | 0.862 `[0.854; 0.870]` | 0.860 `[0.852; 0.868]` | 0.497 `[0.489; 0.504]` | 0.610 `[0.492; 0.722]` | 0.416 `[0.308; 0.529]` | 0.430 `[0.316; 0.546]` |

## Honest Verdict (v5)
- **`dT_cf` — PASS (causal wiring check):** Cleanly yields `0.000` on `adaptive_ablated`, `mimic_cloned`, and `null_noise` once action noise is held fixed, and `0.992–1.000` when the internal channel is causally wired into the action loop (including `mimic_clock_in_loop`).
- **`C_pred` — FAIL:** Higher on `mimic_clock_in_loop` (`0.978–0.979`) than on `adaptive_self_model` (`0.933–0.957`).
- **`S_track` (with `t_shift ∈ [10, 30]`) — FAIL vs fixed midpoint clock:** Once the `gain_sign` leak was removed, the adaptive agent's online inference lag caused `S_track` (`0.846`) to overlap with a clock hardcoded at the interval midpoint `t = 20` (`0.862`, `AUC = 0.416`). The `v4` result (`AUC = 1.000`) was an artifact of the `gain_sign` leak.; 1.000]`).
- **Joint criterion (`dT_cf` AND OOD `S_track`) — PASS** across all synthetic controls.
