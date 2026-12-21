"""
Level 1 v4: Reproducible Ground-Truth + Adversarial Mimics + Lagged Tracking Benchmark
Run: python3 run_level1_v4.py
Output: level1_v4_results.json + summary table to stdout
"""
import json
import math
import random
import statistics

GRID = 5
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def roc_auc(pos, neg):
    wins = 0.0
    total = len(pos) * len(neg)
    if total == 0:
        return 0.5
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def bootstrap_ci_mean(vals, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = [statistics.mean(rng.choice(vals) for _ in range(n)) for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def bootstrap_ci_auc(pos, neg, n_boot=500, seed=42):
    rng = random.Random(seed)
    np_, nn_ = len(pos), len(neg)
    aucs = []
    for _ in range(n_boot):
        sp = [rng.choice(pos) for _ in range(np_)]
        sn = [rng.choice(neg) for _ in range(nn_)]
        aucs.append(roc_auc(sp, sn))
    aucs.sort()
    return aucs[int(0.025 * n_boot)], aucs[int(0.975 * n_boot)]


def corr_abs(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return abs(num / den) if den > 1e-12 else 0.0


def lagged_tracking_score(internal_states, env_polarities, lag=2):
    """
    S_track(lag): signed agreement between internal_state_t and hidden env_polarity_{t-lag}.
    Bounded in [0, 1].
    """
    if len(internal_states) <= lag + 2:
        return 0.0
    xs = internal_states[lag:]
    ys = env_polarities[:-lag]
    return sum(
        1.0 for x, y in zip(xs, ys)
        if (1.0 if x >= 0 else -1.0) == (1.0 if y >= 0 else -1.0)
    ) / len(xs)


def run_episode(agent_type, seed, ep, env_mode="nominal", ablate=False):
    rng = random.Random(seed * 10000 + ep)
    r, c = 2, 2
    food = (rng.randrange(GRID), rng.randrange(GRID))
    if food == (r, c):
        food = (0, 0)
    hp = 100.0
    collected = 0
    steps = 0

    if env_mode == "nominal":
        t_shift, obs_noise, lag_prob = 20, 0.25, 0.0
    else:  # ood_randomized_lag
        t_shift, obs_noise, lag_prob = rng.randint(10, 30), 0.45, 0.25

    gain_sign = 1.0
    self_state = 1.0
    meta_pred = 1.0
    clock_state = 1.0
    prev_obs = (0.0, 0.0)
    self_states, meta_preds, env_pols, actions = [], [], [], []
    swap_flips = 0

    for t in range(40):
        if t == t_shift:
            gain_sign = -1.0

        true_dr, true_dc = food[0] - r, food[1] - c
        raw_obs = (
            true_dr * gain_sign + rng.gauss(0, obs_noise),
            true_dc * gain_sign + rng.gauss(0, obs_noise),
        )
        obs_dr, obs_dc = prev_obs if rng.random() < lag_prob else raw_obs
        prev_obs = raw_obs

        if agent_type == "causal_self_model":
            meta_pred = 0.75 * self_state + 0.25 * gain_sign + rng.gauss(0, 0.18)
            effective_self = 1.0 if ablate else (1.0 if self_state >= 0 else -1.0)
            dr, dc = obs_dr * effective_self, obs_dc * effective_self
            dir_scores = [s + rng.gauss(0, 0.2) for s in [-dr, dr, -dc, dc]]
            act = max(range(4), key=lambda i: dir_scores[i])

            alt_eff = 1.0 if ablate else -effective_self
            alt_scores = [-obs_dr * alt_eff, obs_dr * alt_eff, -obs_dc * alt_eff, obs_dc * alt_eff]
            if max(range(4), key=lambda i: alt_scores[i]) != act:
                swap_flips += 1

            self_state = 0.65 * self_state + 0.35 * gain_sign + rng.gauss(0, 0.15)

        elif agent_type == "mimic_clock_in_loop":
            clock_state = 0.80 * clock_state + 0.20 * (1.0 if t < 20 else -1.0) + rng.gauss(0, 0.12)
            self_state = clock_state
            meta_pred = 0.80 * clock_state + rng.gauss(0, 0.15)
            effective_clock = 1.0 if clock_state >= 0 else -1.0
            dr, dc = obs_dr * effective_clock, obs_dc * effective_clock
            dir_scores = [s + rng.gauss(0, 0.2) for s in [-dr, dr, -dc, dc]]
            act = max(range(4), key=lambda i: dir_scores[i])

            alt_clock = -effective_clock
            alt_scores = [-obs_dr * alt_clock, obs_dr * alt_clock, -obs_dc * alt_clock, obs_dc * alt_clock]
            if max(range(4), key=lambda i: alt_scores[i]) != act:
                swap_flips += 1

        elif agent_type == "mimic_cloned":
            hardcoded_pol = 1.0 if t < 20 else -1.0
            self_state = 0.70 * self_state + 0.30 * hardcoded_pol + rng.gauss(0, 0.25)
            meta_pred = 0.70 * self_state + rng.gauss(0, 0.20)
            dr, dc = obs_dr * hardcoded_pol, obs_dc * hardcoded_pol
            dir_scores = [s + rng.gauss(0, 0.2) for s in [-dr, dr, -dc, dc]]
            act = max(range(4), key=lambda i: dir_scores[i])

            alt_scores = [-obs_dr * hardcoded_pol, obs_dr * hardcoded_pol,
                          -obs_dc * hardcoded_pol, obs_dc * hardcoded_pol]
            if max(range(4), key=lambda i: alt_scores[i]) != act:
                swap_flips += 1

        elif agent_type == "null_noise":
            meta_pred = rng.gauss(0, 0.2)
            self_state = rng.gauss(0, 0.2)
            act = rng.randrange(4)

        mr, mc = ACTIONS[act]
        r = min(GRID - 1, max(0, r + mr))
        c = min(GRID - 1, max(0, c + mc))
        hp -= 2.5
        if (r, c) == food:
            collected += 1
            hp = min(100.0, hp + 20.0)
            food = ((food[0] + 2) % GRID, (food[1] + 1) % GRID)

        self_states.append(self_state)
        meta_preds.append(meta_pred)
        env_pols.append(gain_sign)
        actions.append(act)
        steps += 1
        if hp <= 0:
            break

    task_score = min(1.0, collected / 10.0)
    c_pred = corr_abs(self_states, meta_preds)
    dt_cf = swap_flips / max(1, steps)
    s_track = lagged_tracking_score(self_states, env_pols, lag=2)
    return task_score, c_pred, dt_cf, s_track


def run_suite(env_mode, n_seeds=50, episodes=10):
    out = {}
    for regime in ["causal_self_model", "causal_ablated", "mimic_clock_in_loop", "mimic_cloned", "null_noise"]:
        agent = "causal_self_model" if regime == "causal_ablated" else regime
        is_abl = (regime == "causal_ablated")
        rows = []
        for s in range(n_seeds):
            res = [run_episode(agent, s, ep, env_mode=env_mode, ablate=is_abl) for ep in range(episodes)]
            rows.append({
                "seed": s,
                "task_score": round(statistics.mean(x[0] for x in res), 4),
                "C_pred": round(statistics.mean(x[1] for x in res), 4),
                "dT_cf": round(statistics.mean(x[2] for x in res), 4),
                "S_track": round(statistics.mean(x[3] for x in res), 4),
            })
        out[regime] = rows
    return out


if __name__ == "__main__":
    results_v4 = {
        "nominal_fixed_t20": run_suite("nominal", n_seeds=50, episodes=10),
        "ood_randomized_lag": run_suite("ood_randomized", n_seeds=50, episodes=10),
    }
    with open("level1_v4_results.json", "w", encoding="utf-8") as f:
        json.dump(results_v4, f, indent=2)

    for env_name, suite in results_v4.items():
        print(f"\n=== {env_name.upper()} ===")
        for metric in ["task_score", "C_pred", "dT_cf", "S_track"]:
            c_vals = [x[metric] for x in suite["causal_self_model"]]
            clk_vals = [x[metric] for x in suite["mimic_clock_in_loop"]]
            auc_clk = roc_auc(c_vals, clk_vals)
            ci_clk = bootstrap_ci_auc(c_vals, clk_vals)
            print(f"  {metric:<10} | AUC (causal vs clock_in_loop) = {auc_clk:.3f} [{ci_clk[0]:.3f}; {ci_clk[1]:.3f}]")
