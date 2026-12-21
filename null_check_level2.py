"""Simulated null-data sanity check for Level 2 analysis pipeline."""
import random
import statistics


def bootstrap_ci_mean(vals, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = [statistics.mean(rng.choice(vals) for _ in range(n)) for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def holm_bonferroni(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        adj = max(adj, prev_max)
        adjusted[orig_idx] = adj
        prev_max = adj
    return adjusted


def run_null_simulation(n_seeds=30, n_trials=200):
    false_positives = 0
    for trial in range(n_trials):
        rng = random.Random(trial)
        delta_p2 = [rng.gauss(0.0, 0.05) for _ in range(n_seeds)]
        delta_p0 = [rng.gauss(0.0, 0.05) for _ in range(n_seeds)]
        interaction = [a - b for a, b in zip(delta_p2, delta_p0)]
        lo2, _ = bootstrap_ci_mean(delta_p2, n_boot=200, seed=trial)
        loi, _ = bootstrap_ci_mean(interaction, n_boot=200, seed=trial + 999)
        if lo2 > 0.0 and loi > 0.0:
            false_positives += 1
    fpr = false_positives / n_trials
    print(f"Null simulation complete ({n_trials} trials, n={n_seeds} seeds): FPR = {fpr:.4f}")
    assert fpr < 0.05, f"False positive rate too high: {fpr}"
    print("PASS: Analysis pipeline is well-calibrated under H0.")


if __name__ == "__main__":
    run_null_simulation()
