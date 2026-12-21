# Level 1 Ground-Truth Validation Results (v3)

- **Code:** `run_level1_v3.py`
- **Raw data:** `level1_v3_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed)
- **Metric definitions:**
  - `task_score = min(1.0, food_collected / 10.0)`
  - `C_pred = |corr(self_state_t, meta_pred_t)|`
  - `I_part = max(0, |corr(self_state_t, action_t)| - |corr(shuffled_meta_pred_t, action_t)|)`
  - `dT_cf` = fraction of steps where counterfactually flipping `self_state` *inside the decision loop* changes the chosen action.

## 1. Nominal Benchmark (`nominal_fixed_t20`, fixed shift at `t = 20`)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_adversarial` | `null_noise` | AUC (`c` vs `m`) | AUC (`c` vs `abl`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.895 `[0.891; 0.900]` | 0.488 `[0.485; 0.491]` | 0.984 `[0.980; 0.988]` | 0.073 `[0.065; 0.081]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | Control |
| `C_pred` | 0.970 `[0.969; 0.970]` | 0.970 `[0.969; 0.970]` | 0.968 `[0.967; 0.970]` | 0.133 `[0.125; 0.141]` | 0.601 `[0.491; 0.717]` | 0.500 `[0.383; 0.617]` | **FAIL** |
| `I_part` | 0.013 `[0.010; 0.015]` | 0.321 `[0.300; 0.341]` | 0.006 `[0.005; 0.008]` | 0.055 `[0.048; 0.062]` | 0.719 `[0.606; 0.824]` | 0.000 `[0.000; 0.000]` | **FAIL** |
| `dT_cf` | 1.000 `[1.000; 1.000]` | 0.044 `[0.042; 0.046]` | 0.078 `[0.075; 0.080]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | 1.000 `[1.000; 1.000]` | **PASS** |

## 2. Held-Out OOD Benchmark (`ood_randomized_lag`, `t_shift ∈ [10, 30]`, 25% sensor lag)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_adversarial` | `null_noise` | AUC (`c` vs `m`) | AUC (`c` vs `abl`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.751 `[0.743; 0.760]` | 0.410 `[0.400; 0.422]` | 0.682 `[0.671; 0.694]` | 0.077 `[0.071; 0.085]` | 0.923 `[0.861; 0.971]` | 1.000 `[1.000; 1.000]` | Control |
| `C_pred` | 0.966 `[0.965; 0.967]` | 0.966 `[0.965; 0.967]` | 0.967 `[0.966; 0.969]` | 0.138 `[0.130; 0.145]` | 0.394 `[0.280; 0.500]` | 0.500 `[0.376; 0.619]` | **FAIL** |
| `I_part` | 0.034 `[0.029; 0.039]` | 0.314 `[0.296; 0.332]` | 0.054 `[0.047; 0.061]` | 0.054 `[0.046; 0.061]` | 0.276 `[0.184; 0.386]` | 0.000 `[0.000; 0.000]` | **FAIL** |
| `dT_cf` | 0.998 `[0.997; 0.999]` | 0.052 `[0.048; 0.055]` | 0.069 `[0.065; 0.073]` | 0.000 `[0.000; 0.000]` | 1.000 `[1.000; 1.000]` | 1.000 `[1.000; 1.000]` | **PASS** |

## Summary Verdict
- **`C_pred` — FAIL:** High on `causal_self_model`, `causal_ablated`, and `mimic_adversarial` alike (AUC = `0.601` nominal, `0.394` OOD, `0.500` vs ablated). Detects correlated internal state, not causal usage.
- **`I_part` — FAIL:** Higher on `causal_ablated` (`0.321` / `0.314`) than on `causal_self_model` (`0.013` / `0.034`), and indistinguishable from `null_noise` on OOD.
- **`dT_cf` — PASS (v3 scope):** Separates `causal_self_model` (`0.998–1.000`) from both `causal_ablated` (`0.044–0.052`) and `mimic_adversarial` (`0.069–0.078`). Future `v4` tests must stress-test `dT_cf` against a clock-in-the-decision-loop mimic and a behavioral-cloning mimic.
