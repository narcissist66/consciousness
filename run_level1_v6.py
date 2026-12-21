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
    if len(internal_states) <= lag + 2:
        return 0.0
    xs = internal_states[lag:]
    ys = env_polarities[:-lag]
    return sum(
        1.0 for x, y in zip(xs, ys)
        if (1.0 if x >= 0 else -1.0) == (1.0 if y >= 0 else -1.0)
    ) / len(xs)


def choose_action_with_state(obs_dr, obs_dc, eff_state, noise_vec):
    dr, dc = obs_dr * eff_state, obs_dc * eff_state
    scores = [-dr + noise_vec[0], dr + noise_vec[1], -dc + noise_vec[2], dc + noise_vec[3]]
    return max(range(4), key=lambda i: scores[i])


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
        shift_steps = {20}
        obs_noise, lag_prob = 0.25, 0.0
    else:  # ood_unpredictable_shifts
        # Early/late single shift OR double shift — midpoint clock t=20 cannot guess this
        if rng.random() < 0.5:
            t1 = rng.randint(5, 10)
            t2 = rng.randint(25, 34)
            shift_steps = {t1, t2}
        else:
            shift_steps = {rng.choice([rng.randint(5, 9), rng.randint(31, 35)])}
        obs_noise, lag_prob = 0.40, 0.20

    gain_sign = 1.0
    self_state = 1.0
    meta_pred = 1.0
    clock_state = 1.0
    prev_obs = (0.0, 0.0)
    prev_dist = abs(food[0] - r) + abs(food[1] - c)
    prev_action = None
    prev_obs_used = None
    prev_ate = False

    self_states, meta_preds, env_pols = [], [], []
    swap_flips = 0

    for t in range(40):
        if t in shift_steps:
            gain_sign *= -1.0

        true_dr, true_dc = food[0] - r, food[1] - c
        raw_obs = (
            true_dr * gain_sign + rng.gauss(0, obs_noise),
            true_dc * gain_sign + rng.gauss(0, obs_noise),
        )
        obs_dr, obs_dc = prev_obs if rng.random() < lag_prob else raw_obs
        prev_obs = raw_obs

        act_noise = [rng.gauss(0, 0.2) for _ in range(4)]

        if agent_type == "adaptive_self_model":
            if prev_action is not None and not prev_ate and prev_obs_used is not None:
                cur_dist = abs(food[0] - r) + abs(food[1] - c)
                dist_change = cur_dist - prev_dist
                mr_p, mc_p = ACTIONS[prev_action]
                o_dr, o_dc = prev_obs_used
                align = mr_p * o_dr + mc_p * o_dc
                if abs(align) > 0.3 and dist_change != 0:
                    evidence = 1.0 if (align * (-dist_change)) > 0 else -1.0
                    self_state = 0.55 * self_state + 0.45 * evidence + rng.gauss(0, 0.08)
                else:
                    self_state = 0.90 * self_state + rng.gauss(0, 0.05)

            meta_pred = 0.75 * self_state + rng.gauss(0, 0.18)
            eff_self = 1.0 if ablate else (1.0 if self_state >= 0 else -1.0)
            act = choose_action_with_state(obs_dr, obs_dc, eff_self, act_noise)

            alt_eff = 1.0 if ablate else -eff_self
            alt_act = choose_action_with_state(obs_dr, obs_dc, alt_eff, act_noise)
            if alt_act != act:
                swap_flips += 1

        elif agent_type == "mimic_clock_in_loop":
            clock_state = 0.80 * clock_state + 0.20 * (1.0 if t < 20 else -1.0) + rng.gauss(0, 0.12)
            self_state = clock_state
            meta_pred = 0.80 * clock_state + rng.gauss(0, 0.15)
            eff_clock = 1.0 if clock_state >= 0 else -1.0
            act = choose_action_with_state(obs_dr, obs_dc, eff_clock, act_noise)

            alt_act = choose_action_with_state(obs_dr, obs_dc, -eff_clock, act_noise)
            if alt_act != act:
                swap_flips += 1

        elif agent_type == "mimic_cloned":
            hardcoded_pol = 1.0 if t < 20 else -1.0
            self_state = 0.70 * self_state + 0.30 * hardcoded_pol + rng.gauss(0, 0.25)
            meta_pred = 0.70 * self_state + rng.gauss(0, 0.20)
            act = choose_action_with_state(obs_dr, obs_dc, hardcoded_pol, act_noise)

            alt_act = choose_action_with_state(obs_dr, obs_dc, hardcoded_pol, act_noise)
            if alt_act != act:
                swap_flips += 1

        elif agent_type == "null_noise":
            self_state = rng.gauss(0, 0.2)
            meta_pred = rng.gauss(0, 0.2)
            act = rng.randrange(4)

        prev_dist = abs(food[0] - r) + abs(food[1] - c)
        prev_action = act
        prev_obs_used = (obs_dr, obs_dc)

        mr, mc = ACTIONS[act]
        r = min(GRID - 1, max(0, r + mr))
        c = min(GRID - 1, max(0, c + mc))
        hp -= 2.5
        prev_ate = False
        if (r, c) == food:
            collected += 1
            hp = min(100.0, hp + 20.0)
            food = ((food[0] + 2) % GRID, (food[1] + 1) % GRID)
            prev_ate = True

        self_states.append(self_state)
        meta_preds.append(meta_pred)
        env_pols.append(gain_sign)
        steps += 1
        if hp <= 0:
            break

    task_score = min(1.0, collected / 10.0)
    c_pred = corr_abs(self_states, meta_preds)
    dt_cf = swap_flips / max(1, steps)
    s_track = lagged_tracking_score(self_states, env_pols, lag=2)
    return task_score, c_pred, dt_cf, s_track


def run_suite(env_mode, n_seeds=50, episodes=10):
    regimes = ["adaptive_self_model", "adaptive_ablated", "mimic_clock_in_loop", "mimic_cloned", "null_noise"]
    out = {}
    for regime in regimes:
        agent = "adaptive_self_model" if regime == "adaptive_ablated" else regime
        is_abl = (regime == "adaptive_ablated")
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


results_v6 = {
    "nominal_fixed_t20": run_suite("nominal", n_seeds=50, episodes=10),
    "ood_unpredictable_shifts": run_suite("ood_unpredictable", n_seeds=50, episodes=10),
}

with open("level1_v6_results.json", "w", encoding="utf-8") as f:
    json.dump(results_v6, f, indent=2)

regimes = ["adaptive_self_model", "adaptive_ablated", "mimic_clock_in_loop", "mimic_cloned", "null_noise"]
pairs = [
    ("adaptive vs ablated", "adaptive_ablated"),
    ("adaptive vs clock", "mimic_clock_in_loop"),
    ("adaptive vs cloned", "mimic_cloned"),
]

for env_name, suite in results_v6.items():
    print(f"\n=== {env_name.upper()} ===")
    for metric in ["task_score", "C_pred", "dT_cf", "S_track"]:
        print(f"  [{metric}]")
        for r in regimes:
            vals = [x[metric] for x in suite[r]]
            lo, hi = bootstrap_ci_mean(vals)
            print(f"    {r:<20}: {statistics.mean(vals):.3f} [{lo:.3f}; {hi:.3f}]")
        a_vals = [x[metric] for x in suite["adaptive_self_model"]]
        aucs_str = []
        for label, opp in pairs:
            o_vals = [x[metric] for x in suite[opp]]
            auc = roc_auc(a_vals, o_vals)
            ci = bootstrap_ci_auc(a_vals, o_vals)
            aucs_str.append(f"{label}: {auc:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")
        print("    AUCs -> " + " | ".join(aucs_str))
