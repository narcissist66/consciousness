# Emergent Self-Model Validation — Level 1 (v6)

Leak-free Level 1 validation across 50 independent seeds per regime (10 episodes/seed).

## Files
- `run_level1_v6.py` — validation script and raw JSON generator.
- `level1_v6_results.json` — per-seed results for `nominal_fixed_t20` and `ood_unpredictable_shifts`.
- `RESULTS_LEVEL1.md` — summary table and verdicts.
- `level1_prereg.md` — preregistration criteria.
- `Methodological_Case_Emergent_Behavior_v6.docx` — updated methodological note for v6.

## Run
```bash
python run_level1_v6.py
