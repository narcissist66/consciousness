## Level 1 Status: CLOSED (v2 Ground-Truth + OOD Validated)

Level 1 v2 resolves all prior methodological critiques:
1. `causal_ablated` (frozen `self_state` channel) and `mimic_policy` (hardcoded `t = 20` switch, no internal self-model) are now separate controls.
2. On the nominal benchmark (`nominal_fixed_t20`), `mimic_policy` matches or exceeds `causal_self_model` in `task_score`, so behavior alone cannot separate them.
3. Degenerate Welch *t* / Cohen's *d* are replaced with non-overlapping `[min; max]` ranges and `ROC AUC`.
4. `dT_cf = 0.000` on `mimic_policy` and `null_noise` is explicitly noted as an architectural property (**by construction**), not an independent false-positive test.
5. Frozen metrics (`C_pred`, `dT_cf`) were evaluated on a held-out OOD benchmark (`ood_randomized_lag`: randomized `t_shift ∈ [10, 30]`, 25% sensor lag, higher noise).

### Files
- `level1_v2_results.json` — raw per-seed logs (`n = 50` independent seeds, 10 episodes/seed) for both `nominal_fixed_t20` and `ood_randomized_lag`.
- `RESULTS_LEVEL1.md` — full summary table with ranges and `ROC AUC`.
