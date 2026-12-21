# Emergent Self-Model Validation (Level 1 & Level 2)

Methodological benchmark testing whether standard self-model metrics (`C_pred`, `dT_cf`, `S_track`) distinguish genuine adaptive internal representations from mimics and architectural artifacts.

## Repository Structure

### Level 1 — Handcrafted Agents (v6, Exploratory / Post-Hoc)
- `run_level1_v6.py` — leak-free validation script (`n = 50` seeds/regime, 10 episodes/seed).
- `level1_v6_results.json` — raw per-seed outputs for `nominal_fixed_t20` and `ood_unpredictable_shifts`.
- `RESULTS_LEVEL1.md` — full summary of both regimes, v4→v5→v6 leakage history, and verdicts.
- `LEVEL1_V6_RESULTS_DETAILED.md` — detailed post-hoc v6 results.
- `Methodological_Case_Emergent_Behavior_v6.docx` — updated methodological report.

**Level 1 Summary:** `C_pred` fails (mimics score higher); `dT_cf` passes (causal wiring check); `S_track` fails on predictable `t=20` shifts (`AUC = 0.103 / 0.120`) and passes only on the post-hoc redesigned unpredictable-shift regime (`AUC = 1.000`).

### Level 2 — Evolved 16-Unit tanh-RNNs (Preregistered)
- `level2_prereg.md` — preregistration protocol (conditions `P0_static`, `P1_rare`, `P2_frequent_ood`, controls `FF_window4`, `RNN_random`, `Probe_shuffled`).
- `null_check_level2.py` — simulated null-data calibration check (`200 trials, n=30` → `FPR = 0.0100`, PASS).
- `run_level2.py` — evolution, linear probing, and activation patching script.
- `level2_confirm_results.json` — raw confirmatory outputs (`seeds 1000–1029`).
- `RESULTS_LEVEL2.md` — full Level 2 results and verdicts.

**Level 2 Summary:** The primary causal-patching interaction (`ΔP2 − ΔP0 = +0.1126`, 95% CI `[+0.048; +0.185]`) passes, **but the emergent self-model hypothesis is falsified** by the Hewitt & Liang control: untrained `RNN_random` matches or exceeds `RNN_evolved` on `S_track` (`0.720` vs `0.673`) and `dT_cf_patch` (`0.461` vs `0.389`) under `P2_frequent_ood`.

## Quick Run
```bash
python run_level1_v6.py
python null_check_level2.py
python run_level2.py --mode confirm
