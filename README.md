# Level 1 — Methodological Validation Package

This repository documents **Level 1** (methodological validation) of a study on emergent behavior and self-modeling in minimal recurrent neural networks on a 5×5 grid. The goal is to separate genuine functional signals from noise, selection artifacts, and null-model baselines before moving to Level 2 (evolved populations).

## Current Status
- **Manuscript (`v7`):** A methodological case study featuring ablations (`n = 10` independent seeds), homeostatic strategy comparison (A vs. B), and static null-model checks (`target`, `shuffled_W`, `frozen_meta`, `random_init`)[cite: 4].
- **Validation Module (`validate_level1.py`):** Computes Welch's t-test, Cohen's *d*, 95% bootstrap confidence intervals for mean differences, and power-analysis sample size guidelines (following Colas et al., 2018)[cite: 4].
- **Known Limitations / Failed Proxies:** Under the current post hoc falsification criteria, `Corr-I` and `T_swap` failed to distinguish the `target` configuration from random/shuffled baselines (`p ≈ 0.64–0.81`), and `Closure (C)` exhibited structural circularity due to manual scaling of recurrent weights (`×1.8`)[cite: 4].

## Mandatory Reporting Rules
1. **Unit of analysis:** Independent `seed` (episode scores are averaged within each seed prior to testing to prevent pseudoreplication)[cite: 4].
2. **Required statistics:** `mean ± SD`, Welch's *t*, *p*-value (report `< 0.001`, never `0.000`), Cohen's *d*, and 95% bootstrap CI.
3. **Data separation:** Clearly separate synthetic/demo arrays from actual simulation logs.
4. **Pre-registration:** Commit falsification criteria and analysis scripts **prior to** running new Level 2 experiments[cite: 4].

## Repository Structure
- `stats_ablation.py` — ablation tests and homeostatic comparison scripts[cite: 4].
- `null_models_check.py` — static null-model evaluation (`C`, `Corr-I`, `1-LZ`, `T_swap`)[cite: 4].
- `validate_level1.py` — standardized statistical reporting module.
- `results/` — raw per-seed arrays (JSON/CSV) *(to be populated from real runs)*.
