# Level 1 Ground-Truth Validation Results

- **Benchmark:** 5×5 grid with hidden sensor-polarity inversion at step 20
- **Sample size:** `n = 50` independent seeds per regime (10 episodes averaged per seed)
- **Raw data:** `level1_grid5x5_benchmark_final.json`
- **Pre-registration:** `level1_prereg.md`

| Metric | Comparison | Group 1 (mean ± SD) | Group 2 (mean ± SD) | Welch *t* | *p*-value | Cohen's *d* | 95% Bootstrap CI | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task_score` | `causal` full vs ablated | 1.000 ± 0.000 | 0.825 ± 0.012 | +105.18 | < 0.001 | +21.04 | [+0.172; +0.178] | PASS |
| `task_score` | `causal` vs `mimic` | 1.000 ± 0.000 | 0.825 ± 0.012 | +105.18 | < 0.001 | +21.04 | [+0.172; +0.178] | PASS |
| `task_score` | `causal` vs `null_noise` | 1.000 ± 0.000 | 0.120 ± 0.038 | +165.03 | < 0.001 | +33.01 | [+0.870; +0.890] | PASS |
| `C_pred` | `causal` vs `mimic` | 0.996 ± 0.000 | 0.123 ± 0.034 | +184.08 | < 0.001 | +36.82 | [+0.864; +0.882] | PASS |
| `I_part` | `causal` vs `mimic` | 0.010 ± 0.008 | 0.055 ± 0.029 | -10.49 | < 0.001 | -2.10 | [-0.054; -0.037] | FAIL |
| `dT_cf` | `causal` vs `mimic` | 0.720 ± 0.023 | 0.000 ± 0.000 | +218.46 | < 0.001 | +43.69 | [+0.714; +0.726] | PASS |
| `dT_cf` | `mimic` vs `null_noise` | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.00 | 1.000 | +0.00 | [+0.000; +0.000] | PASS (no FP) |
