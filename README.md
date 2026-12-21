# Emergent Self-Model Validation — Level 1 (v6, Exploratory)

Post-redesign, leak-free Level 1 validation across 50 independent seeds per regime (10 episodes/seed). These v6 results are **exploratory / post-hoc** (the unpredictable-shift regime was redesigned after `S_track` failed against `mimic_clock_in_loop` in v5), and no preregistration tag existed prior to execution.

## Files
- `run_level1_v6.py` — leak-free validation script and JSON generator.
- `level1_v6_results.json` — raw per-seed outputs for `nominal_fixed_t20` and `ood_unpredictable_shifts`.
- `RESULTS_LEVEL1.md` — full summary of both regimes, v4→v5→v6 history, and honest verdicts.
- `LEVEL1_V6_RESULTS_DETAILED.md` — detailed post-hoc v6 results (renamed from `level1_prereg.md`).
- `Methodological_Case_Emergent_Behavior_v6.docx` — updated methodological report with both regimes and full v4→v5→v6 disclosure.

## Quick Run
```bash
python run_level1_v6.py
