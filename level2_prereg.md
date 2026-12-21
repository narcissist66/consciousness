# Level 2 Preregistration: Emergent Self-Models in Evolved Recurrent Neural Networks

- **Status:** PREREGISTERED (must be committed and tagged `level2-prereg` BEFORE running confirmatory seeds `1000–1029`).
- **Unit of Analysis:** One independent evolutionary run (seed).
- **Code Commit Hash (to be filled prior to confirmatory run):** `<COMMIT_HASH>`

---

## 1. Independent Variable: Environmental Pressure
To distinguish *solving the task* from *developing an emergent self-model*, we evolve identical `tanh`-RNN agents (16 hidden units) under three environmental pressure conditions:
1. **`P0_static` (no shifts):** `gain_sign = +1` throughout every episode. Baseline control where no polarity tracking is required.
2. **`P1_rare` (rare predictable/semi-predictable shifts):** `0–1` polarity shift per episode (fixed window `t ∈ [18, 22]`).
3. **`P2_frequent_ood` (frequent unpredictable shifts):** `1–3` unpredictable polarity shifts per episode, observation noise (`0.40`), and observation lag probability (`0.20`).

**Core Emergence Hypothesis:** Both probe decodability (`S_track`) and causal intervention sensitivity (`dT_cf_patch`) along the probed direction `w` increase monotonically with environmental pressure (`P2_frequent_ood > P1_rare > P0_static`).

---

## 2. Models & Controls (5 Regimes)
1. **`RNN_evolved` (target):** 16-unit `tanh`-RNN evolved via Evolution Strategies (ES) on the respective pressure condition (`P0`, `P1`, `P2`).
2. **`FF_window4` (strong non-recurrent alternative):** Feedforward MLP receiving a sliding window of the last **4 timesteps** of inputs (no recurrent state). Tests whether polarity can be inferred from short history without persistent internal state.
3. **`BC_narrow` (behavioral cloning mimic):** Same 16-unit `tanh`-RNN trained **narrowly** via supervised learning only on nominal `P1`-style shifts until in-distribution action agreement matches `RNN_evolved`. Evaluated OOD under `P2_frequent_ood`.
4. **`RNN_random` (Hewitt & Liang structural control):** Untrained, randomly initialized 16-unit `tanh`-RNN evaluated with the identical probing pipeline.
5. **`Probe_shuffled` (Hewitt & Liang selectivity control):** Identical trained `RNN_evolved` hidden states, but linear probe trained on randomly shuffled polarity labels.

---

## 3. Probing & Causal Intervention Protocol
- **Split:** Linear probe direction `w` is fit via ridge/logistic regression on **Split A** (probe-train episodes) and evaluated exclusively on **Split B** (independent held-out episodes).
- **`S_track` (decodability):** Lagged polarity tracking accuracy along `w` on Split B.
- **`dT_cf_patch` (activation patching, NOT sign flip):** At each step on Split B, project `h_t` onto `w` and replace the scalar component along `w` with the **empirical mean projection for the opposite polarity** estimated on Split A (`h_t' = h_t + (mu_opp - h_t·w) w`).
- **Random-direction control (`dT_cf_rand`):** Repeat the exact same activation-patching magnitude along **10 random unit vectors** orthogonal to `w` (mean action-flip rate).

---

## 4. Criteria & Multiple-Comparison Correction (Relative Thresholds)
All thresholds are **relative to controls**, not hardcoded from Level 1.

### Primary Criterion (Confirmatory)
- **Δ`dT_cf` under `P2_frequent_ood`:** Mean paired difference `(dT_cf_patch − dT_cf_rand)` across seeds `1000–1029` must have a **95% bootstrap CI strictly > 0** AND exceed the same difference in `P0_static` (interaction test: `ΔP2 − ΔP0` 95% CI strictly > 0).

### Secondary Criteria (Holm-Bonferroni corrected, α = 0.05)
1. **Selectivity (Hewitt & Liang):** `S_track(RNN_evolved) − S_track(Probe_shuffled)` and `S_track(RNN_evolved) − S_track(RNN_random)` on `P2_frequent_ood`.
2. **Pressure gradient:** `S_track(P2_frequent_ood) > S_track(P0_static)`.
3. **OOD vs Narrow BC:** `S_track(RNN_evolved, P2) − S_track(BC_narrow, P2)` and `dT_cf_patch(RNN_evolved, P2) − dT_cf_patch(BC_narrow, P2)`. *(If `BC_narrow` learns an equivalent representation, this is reported as a substantive finding rather than a failure.)*
4. **Recurrence vs Windowed FF:** `task_score` and `S_track` comparison between `RNN_evolved` and `FF_window4` under `P2_frequent_ood`.

### Falsification / Hypothesis Failure Rule
The emergent self-model hypothesis is **falsified** if:
- The primary criterion fails (95% CI of `ΔP2` or `ΔP2 − ΔP0` includes `0`), OR
- `RNN_evolved` fails to outperform `RNN_random` / `Probe_shuffled` on selectivity after Holm correction.

---

## 5. Sample Size, Seed Split & Exclusion Rules
- **Sample size:** **n = 30 independent evolutionary runs per condition** (unit of analysis = run).
- **Exploratory / tuning seeds:** `0–19` (used for hyperparameter checks, debugging, and verifying the analysis pipeline on simulated null data).
- **Confirmatory (sealed) seeds:** `1000–1029` (executed **once** after tagging `level2-prereg` and recording `<COMMIT_HASH>`).
- **Non-learning / collapsed runs:** **NO runs are dropped.** Any evolutionary run that fails to learn is **retained in the primary intention-to-treat analysis**; a sensitivity analysis excluding collapsed runs may be reported separately as clearly labeled secondary output.
- **Technical exclusions only:** Corrupted output files or unrecoverable runtime crashes (must be logged with seed and traceback).
