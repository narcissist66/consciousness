# Emergent Behavior & Self-Modeling Audit (5×5 Grid)

## Status: Level 1 Complete (v4 — Synthetic Control Metric Validation)

This repository publishes executable code, raw per-seed logs (`n = 50`), and formal metric definitions validating proxy self-modeling metrics against ablations, null models, and adversarial mimics (including an in-loop internal clock mimic and a behavioral clone). Level 2 evaluation on evolved neural networks remains future work.

### Key Findings (v4)
- **`C_pred` — FAIL** (and `I_part` from `v3` — **FAIL**): Cannot distinguish causal self-modeling from adversarial mimics.
- **`dT_cf` — PARTIAL**: Verifies causal wiring inside the decision loop, but fails against `mimic_clock_in_loop` (`AUC = 0.500` nominal, `0.498` OOD).
- **`S_track` (lagged tracking on OOD) — PASS**: Separates `causal_self_model` (`0.976`) from `mimic_clock_in_loop` (`0.863`) and `mimic_cloned` (`0.861`), `AUC = 1.000 [1.000; 1.000]`.
- **Conclusion:** Only the **joint criterion (`dT_cf` AND OOD `S_track`)** passes all synthetic controls.

### Reproduce
```bash
python3 run_level1_v4.py
