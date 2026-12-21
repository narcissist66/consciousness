# Level 1 Ground-Truth Validation Results (v6 — Complete, No Hidden-State Leak)

- **Code:** `run_level1_v6.py`
- **Raw data:** `level1_v6_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed)
- **Methodological guarantees:**
  1. Zero hidden-state leak: no agent receives `gain_sign`; all agents observe identical noisy/lagged vectors. `adaptive_self_model` infers polarity online purely from prediction error on distance change.
  2. Controlled counterfactual intervention: `dT_cf` applies `do(self_state -> -self_state)` with the observation and action-noise vector held fixed.
  3. Unpredictable OOD regime (`ood_unpredictable_shifts`): early/late single shift (`t ∈ [5, 9]` or `[31, 35]`) or double shift (`t1 ∈ [5, 10]`, `t2 ∈ [25, 34]`), preventing midpoint clock guessing.

## Held-Out OOD Benchmark (`ood_unpredictable_shifts`)

| Metric | `adaptive_self_model` | `adaptive_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`a` vs `abl`) | AUC (`a` vs `clk`) | AUC (`a` vs `cln`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.643 `[0.631; 0.654]` | 0.364 `[0.345; 0.381]` | 0.414 `[0.399; 0.430]` | 0.445 `[0.433; 0.459]` | 0.074 `[0.067; 0.081]` | 1.000 `[1.000; 1.000]` | 0.999 `[0.996; 1.000]` | 0.998 `[0.993; 1.000]` |
| `C_pred` | 0.921 `[0.915; 0.927]` | 0.877 `[0.872; 0.883]` | 0.979 `[0.978; 0.979]` | 0.960 `[0.959; 0.961]` | 0.122 `[0.115; 0.130]` | 0.917 `[0.856; 0.975]` | 0.000 `[0.000; 0.000]` | 0.002 `[0.000; 0.006]` |
| `dT_cf` | 0.993 `[0.992; 0.994]` | 0.000 `[0.000; 0.000]` | 0.994 `[0.993; 0.994]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | 0.481 `[0.369; 0.590]` | 1.000 `[1.000; 1.000]` |
| `S_track` | 0.831 `[0.817; 0.844]` | 0.784 `[0.768; 0.801]` | 0.550 `[0.540; 0.562]` | 0.565 `[0.555; 0.576]` | 0.495 `[0.488; 0.503]` | 0.732 `[0.623; 0.826]` | 1.000 `[1.000; 1.000]` | 1.000 `[1.000; 1.000]` |

## Verdict
- **`C_pred` — FAIL** (higher on mimics than on the adaptive agent).
- **`dT_cf` — PASS (causal wiring check):** cleanly yields `0.000` when the internal channel is not causally used (`adaptive_ablated`, `mimic_cloned`, `null_noise`) and `0.993–0.994` when wired in.
- **`S_track` (OOD) — PASS (adaptive tracking check):** separates `adaptive_self_model` (`0.831`) from both `mimic_clock_in_loop` (`0.550`) and `mimic_cloned` (`0.565`), `AUC = 1.000 [1.000; 1.000]`.
- **Joint Criterion (`dT_cf` AND OOD `S_track`) — PASS.** Level 1 metric validation is complete; Level 2 (evolved neural networks) is future work.
