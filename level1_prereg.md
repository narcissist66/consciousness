# Level 1 Protocol & Status (`level1_prereg.md`)

## Transparency Statement
Iterations **`v1–v4`** were conducted as **exploratory, iterative methodological audits**. No prior external pre-registration (e.g., OSF) or earlier Git commit history is claimed for `v1–v4`.

## Criteria Classification (v4)
- **Pre-existing checks carried over from v2/v3:**
  - `task_score`: `min(1.0, food_collected / 10.0)` (bounded control in `[0, 1]`).
  - `C_pred`: `|corr(self_state_t, meta_pred_t)|` — failed adversarial mimic control (`AUC = 0.004` nominal, `0.000` OOD).
  - `dT_cf`: counterfactual sign-flip of `self_state` inside the decision loop — passed vs `causal_ablated` and `mimic_cloned`, failed vs `mimic_clock_in_loop` (`AUC = 0.500` nominal, `0.498` OOD).
- **Exploratory addition introduced in v4:**
  - `S_track(lag=2)`: lagged signed agreement between `internal_state_t` and hidden `env_polarity_{t-2}` under randomized OOD shifts (`t_shift ∈ [10, 30]`, 25% sensor lag). Passed OOD separation (`AUC = 1.000 [1.000; 1.000]` vs both `mimic_clock_in_loop` and `mimic_cloned`).

## Frozen Gate for Level 2 (Evolved Neural Networks)
Before running Level 2, the joint pass criterion is **frozen** at this commit/tag:
1. High `dT_cf` (internal channel causally used in the decision loop), **AND**
2. High OOD `S_track(lag=2)` (internal state tracks unobservable, randomized environment shifts rather than a fixed schedule),
3. Evaluated across `n >= 50` independent seeds with bootstrap 95% CIs and ROC AUC against matched ablated and mimic controls.
