# Level 2 Results: Emergent Self-Models in Evolved 16-Unit tanh-RNNs

- **Null Calibration Check:** `200 trials, n=30` → **`FPR = 0.0100` (PASS)**
- **Sample Size:** `n = 30` independent runs per condition (`mode=confirm`, seeds `1000–1029`).

## 1. Summary Table (95% Bootstrap CI)

### `P0_static`
| Regime | `task_score` | `S_track` | `dT_cf_patch` | `dT_cf_rand` |
| :--- | :---: | :---: | :---: | :---: |
| `RNN_evolved` | 0.280 `[0.222; 0.346]` | 0.473 `[0.419; 0.526]` | 0.115 `[0.089; 0.159]` | 0.115 `[0.096; 0.140]` |
| `FF_window4` | 0.253 `[0.203; 0.306]` | 0.527 `[0.467; 0.584]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` |
| `RNN_random` | 0.045 `[0.024; 0.073]` | 0.505 `[0.405; 0.586]` | 0.097 `[0.063; 0.137]` | 0.106 `[0.078; 0.144]` |
| `Probe_shuffled` | 0.280 `[0.222; 0.346]` | 0.473 `[0.419; 0.526]` | 0.115 `[0.089; 0.159]` | 0.112 `[0.090; 0.137]` |

### `P1_rare`
| Regime | `task_score` | `S_track` | `dT_cf_patch` | `dT_cf_rand` |
| :--- | :---: | :---: | :---: | :---: |
| `RNN_evolved` | 0.114 `[0.085; 0.147]` | 0.699 `[0.620; 0.767]` | 0.353 `[0.271; 0.436]` | 0.275 `[0.240; 0.318]` |
| `FF_window4` | 0.157 `[0.107; 0.212]` | 0.661 `[0.602; 0.714]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` |
| `RNN_random` | 0.044 `[0.028; 0.065]` | 0.655 `[0.587; 0.726]` | 0.468 `[0.380; 0.553]` | 0.348 `[0.295; 0.396]` |
| `Probe_shuffled` | 0.114 `[0.085; 0.147]` | 0.479 `[0.415; 0.552]` | 0.184 `[0.150; 0.219]` | 0.146 `[0.120; 0.177]` |

### `P2_frequent_ood`
| Regime | `task_score` | `S_track` | `dT_cf_patch` | `dT_cf_rand` |
| :--- | :---: | :---: | :---: | :---: |
| `RNN_evolved` | 0.071 `[0.053; 0.090]` | 0.673 `[0.604; 0.746]` | 0.389 `[0.314; 0.472]` | 0.276 `[0.238; 0.315]` |
| `FF_window4` | 0.092 `[0.068; 0.121]` | 0.657 `[0.612; 0.698]` | 0.000 `[0.000; 0.000]` | 0.000 `[0.000; 0.000]` |
| `RNN_random` | 0.048 `[0.034; 0.061]` | 0.720 `[0.645; 0.786]` | 0.461 `[0.389; 0.526]` | 0.366 `[0.321; 0.401]` |
| `Probe_shuffled` | 0.071 `[0.053; 0.090]` | 0.579 `[0.496; 0.656]` | 0.213 `[0.168; 0.270]` | 0.154 `[0.131; 0.182]` |

## 2. Primary Criterion
- **`delta_P2` (`dT_cf_patch − dT_cf_rand`):** `+0.1124` `[+0.0443; +0.1906]` → **PASS** (95% CI > 0)
- **`delta_P0` (`dT_cf_patch − dT_cf_rand`):** `-0.0002` `[-0.0244; +0.0278]`
- **Interaction (`ΔP2 − ΔP0`):** `+0.1126` `[+0.0478; +0.1850]` → **PASS** (95% CI > 0)

## 3. Falsification Verdict (Hewitt & Liang Selectivity Control)
- **Overall Hypothesis Verdict: FALSIFIED under current evolution budget.**
- Although the primary causal-patching interaction (`ΔP2 − ΔP0`) passes, **`RNN_evolved` fails to outperform `RNN_random`** on `S_track` under `P2_frequent_ood` (`0.673` vs `0.720`) and shows comparable `dT_cf_patch` (`0.389` vs `0.461`).
- Additionally, `task_score` remains low under `P2_frequent_ood` (`0.071` vs `0.048` random, `0.092` `FF_window4`), indicating that the short ES budget did not yield strong adaptive policies.
- **Takeaway:** Without the `RNN_random` control, the positive `ΔP2 − ΔP0` interaction could have been misattributed to an *evolved* self-model rather than the intrinsic reservoir/input properties of the RNN architecture.
