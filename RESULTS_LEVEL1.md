# Level 1 Ground-Truth Validation Results (v2)

- **Sample size:** `n = 50` independent seeds per regime (10 episodes averaged per seed)
- **Raw data:** `level1_v2_results.json`
- **Note on `dT_cf`:** `dT_cf = 0.000` for `mimic_policy` and `null_noise` holds *by construction* (no internal `self_state` channel to swap) and is not treated as an independent false-positive test.

## 1. Nominal Benchmark (`nominal_fixed_t20`, fixed shift at `t = 20`)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_policy` | `null_noise` | ROC AUC (`causal` vs `mimic`) | ROC AUC (`causal` vs `ablated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 1.119 `[1.062; 1.163]` | 0.610 `[0.575; 0.625]` | 1.228 `[1.175; 1.250]` | 0.091 `[0.025; 0.175]` | **0.000** | **1.000** |
| `C_pred` | 0.970 `[0.965; 0.975]` | 0.970 `[0.965; 0.975]` | 0.127 `[0.064; 0.179]` | 0.133 `[0.074; 0.198]` | **1.000** | 0.500 |
| `dT_cf` | 1.000 `[1.000; 1.000]` | 1.000 `[1.000; 1.000]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | **1.000*** | 0.500 |

## 2. Held-Out OOD Benchmark (`ood_randomized_lag`, `t_shift ∈ [10, 30]`, 25% sensor lag)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_policy` | `null_noise` | ROC AUC (`causal` vs `mimic`) | ROC AUC (`causal` vs `ablated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.939 `[0.863; 1.050]` | 0.513 `[0.400; 0.650]` | 0.853 `[0.725; 0.950]` | 0.097 `[0.025; 0.175]` | **0.923** | **1.000** |
| `C_pred` | 0.966 `[0.961; 0.973]` | 0.966 `[0.961; 0.973]` | 0.135 `[0.078; 0.202]` | 0.138 `[0.076; 0.199]` | **1.000** | 0.500 |
| `dT_cf` | 0.998 `[0.993; 1.000]` | 0.998 `[0.993; 1.000]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` | **1.000*** | 0.476 |

\* *By construction (mimic and null_noise have no causal self_state channel).*

## Summary Verdict
- **Causal ablation check:** PASSED on both nominal (`1.119` → `0.610`) and OOD (`0.939` → `0.513`), `ROC AUC = 1.000`.
- **Behavior-matched separation:** On `nominal_fixed_t20`, `mimic_policy` achieves higher `task_score` (`1.228` vs `1.119`), yet `C_pred` cleanly separates the two agents (`[0.965; 0.975]` vs `[0.064; 0.179]`, `ROC AUC = 1.000`).
- **OOD generalization:** `C_pred` maintains `ROC AUC = 1.000` under randomized shift timing and sensor lag, while `causal_self_model` outperforms the hardcoded mimic (`0.939` vs `0.853`, `ROC AUC = 0.923`).
