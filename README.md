# Emergent Behavior & Self-Modeling Audit (5×5 Grid)

## Status: Level 1 Complete (v4 — Synthetic Control Metric Validation)

This repository publishes executable code, raw per-seed logs (`n = 50`), and formal metric definitions validating proxy self-modeling metrics against ablations, null models, and adversarial mimics (including an in-loop internal clock mimic and a behavioral clone). Level 2 evaluation on evolved neural networks remains future work.

### Key Findings (v4)
- **`C_pred` — FAIL** (and `I_part` from `v3` — **FAIL**): Cannot distinguish causal self-modeling from adversarial mimics.
- **`dT_cf` — PARTIAL**: Verifies causal wiring inside the decision loop, but fails against `mimic_clock_in_loop` (`AUC = 0.500` nominal, `0.498` OOD).
- **`S_track` (lagged tracking on OOD) — PASS**: Separates `causal_self_model` (`0.976`) from `mimic_clock_in_loop` (`0.863`) and `mimic_cloned` (`0.861`), `AUC = 1.000 [1.000; 1.000]`.
- **Conclusion:** Only the **joint criterion (`dT_cf` AND OOD `S_track`)** passes all synthetic controls.

### Formal Definition of `S_track`
For an episode of length $T$ with internal state sequence $s_0, \dots, s_{T-1}$ and hidden environment polarity sequence $e_0, \dots, e_{T-1} \in \{-1, +1\}$ (and lag $L = 2$):

$$S_{\text{track}}(L) = \frac{1}{T - L} \sum_{t=L}^{T-1} \mathbb{I}\!\left[\operatorname{sgn}(s_t) = \operatorname{sgn}(e_{t-L})\right]$$

where $\operatorname{sgn}(x) = +1$ if $x \ge 0$ else $-1$, and $\mathbb{I}[\cdot]$ is the indicator function. `S_track` is bounded in $[0, 1]$ (random baseline $\approx 0.50$). It returns `0.0` if $T \le L + 2$.

### Reproduce
```bash
python3 run_level1_v4.py

