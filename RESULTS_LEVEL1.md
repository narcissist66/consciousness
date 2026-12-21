# Level 1 Ground-Truth Validation Results (v4 — Complete)

- **Code:** `run_level1_v4.py`
- **Raw data:** `level1_v4_results.json` (`n = 50` independent seeds per regime, 10 episodes/seed)
- **Status:** **Level 1 COMPLETE** (metric validation on synthetic controls). Level 2 (evolved neural networks) is future work.
- ### Formal Definition of `S_track`
For an episode of length $T$ with internal state sequence $s_0, \dots, s_{T-1}$ and hidden environment polarity sequence $e_0, \dots, e_{T-1} \in \{-1, +1\}$ (and lag $L = 2$):

$$S_{\text{track}}(L) = \frac{1}{T - L} \sum_{t=L}^{T-1} \mathbb{I}\!\left[\operatorname{sgn}(s_t) = \operatorname{sgn}(e_{t-L})\right]$$

where $\operatorname{sgn}(x) = +1$ if $x \ge 0$ else $-1$, and $\mathbb{I}[\cdot]$ is the indicator function. `S_track` is bounded in $[0, 1]$ (random baseline $\approx 0.50$). It returns `0.0` if $T \le L + 2$.

## 1. Nominal Benchmark (`nominal_fixed_t20`, fixed shift at `t = 20`)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`c` vs `clk`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.895 `[0.891; 0.900]` | 0.488 `[0.485; 0.491]` | 0.882 `[0.877; 0.887]` | 0.984 `[0.980; 0.988]` | 0.073 `[0.065; 0.081]` | 0.721 `[0.624; 0.811]` | Control |
| `C_pred` | 0.970 `[0.969; 0.970]` | 0.970 `[0.969; 0.970]` | 0.978 `[0.978; 0.979]` | 0.959 `[0.958; 0.960]` | 0.133 `[0.125; 0.141]` | 0.004 `[0.000; 0.014]` | **FAIL** |
| `dT_cf` | 1.000 `[1.000; 1.000]` | 0.044 `[0.042; 0.046]` | 1.000 `[1.000; 1.000]` | 0.078 `[0.075; 0.080]` | 0.000 `[0.000; 0.000]` | 0.500 `[0.500; 0.500]` | **PARTIAL** (in-loop only) |
| `S_track` | 0.977 `[0.975; 0.978]` | 0.977 `[0.975; 0.978]` | 0.977 `[0.975; 0.978]` | 0.972 `[0.970; 0.974]` | 0.508 `[0.501; 0.515]` | 0.491 `[0.371; 0.606]` | Control (nominal) |

## 2. Held-Out OOD Benchmark (`ood_randomized_lag`, `t_shift ∈ [10, 30]`, 25% sensor lag)

| Metric | `causal_self_model` | `causal_ablated` | `mimic_clock_in_loop` | `mimic_cloned` | `null_noise` | AUC (`c` vs `clk`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | 0.751 `[0.743; 0.760]` | 0.410 `[0.400; 0.422]` | 0.673 `[0.664; 0.682]` | 0.682 `[0.671; 0.694]` | 0.077 `[0.071; 0.085]` | 0.969 `[0.933; 0.993]` | Control |
| `C_pred` | 0.966 `[0.965; 0.967]` | 0.966 `[0.965; 0.967]` | 0.978 `[0.978; 0.979]` | 0.959 `[0.958; 0.960]` | 0.138 `[0.130; 0.145]` | 0.000 `[0.000; 0.000]` | **FAIL** |
| `dT_cf` | 0.998 `[0.997; 0.999]` | 0.052 `[0.048; 0.055]` | 0.998 `[0.998; 0.999]` | 0.069 `[0.065; 0.073]` | 0.000 `[0.000; 0.000]` | 0.498 `[0.395; 0.593]` | **PARTIAL** (in-loop only) |
| `S_track` | 0.976 `[0.975; 0.978]` | 0.976 `[0.975; 0.978]` | 0.863 `[0.856; 0.870]` | 0.861 `[0.854; 0.868]` | 0.509 `[0.502; 0.516]` | 1.000 `[1.000; 1.000]` | **PASS** (OOD) |

## Verdict
- **`C_pred` — FAIL** (and `I_part` from `v3` — **FAIL**).
- **`dT_cf` — PARTIAL**: confirms causal wiring inside the decision loop, but is fooled by `mimic_clock_in_loop` (`AUC = 0.500 / 0.498`).
- **`S_track` (OOD) — PASS**: separates adaptive tracking from fixed-schedule mimics (`AUC = 1.000 [1.000; 1.000]`).
- **Joint criterion (`dT_cf` AND OOD `S_track`) — PASS** across all synthetic controls.
