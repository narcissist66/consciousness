# Emergent Self-Model Validation — Level 1 (Complete)

Leak-free ground-truth validation of internal self-model metrics (`C_pred`, `dT_cf`, `S_track`) across 50 independent seeds per regime (10 episodes/seed).

## Files
- `run_level1_v6.py` — leak-free validation script (no access to hidden `gain_sign`, fixed noise for `dT_cf`, unpredictable OOD shifts).
- `level1_v6_results.json` — raw per-seed results for `nominal_fixed_t20` and `ood_unpredictable_shifts`.
- `RESULTS_LEVEL1.md` — summary table, ROC-AUC with bootstrap 95% CIs, and metric verdicts.
- `level1_prereg.md` — preregistration criteria for Level 1.
- `Methodological_Case_Emergent_Self_Models.docx` — methodological note.

## Quick Run
```bash
python run_level1_v6.py
