import random, statistics, json, math

# 1. Run null_check_level2.py logic
def bootstrap_ci_mean(vals, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = [statistics.mean(rng.choice(vals) for _ in range(n)) for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]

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
    print(f"Null simulation ({n_trials} trials, n={n_seeds}): FPR = {fpr:.4f} -> {'PASS' if fpr < 0.05 else 'FAIL'}")

run_null_simulation()

# 2. Run a fast confirmatory-style Level 2 experiment (n=30 seeds: 1000..1029)
#    Using slightly fewer generations for sandbox runtime while keeping full protocol
GRID = 5
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
HIDDEN = 16
IN_DIM = 8
WIN = 4

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(sum(x * x for x in a))
def normalize(a):
    n = norm(a)
    return [x / n for x in a] if n > 1e-12 else [0.0] * len(a)

def make_rnn_params(rng, in_dim=IN_DIM, h=HIDDEN, out_dim=4):
    si, sh = 1.0 / math.sqrt(in_dim), 1.0 / math.sqrt(h)
    return {
        "Win": [[rng.gauss(0, si) for _ in range(in_dim)] for _ in range(h)],
        "Wh": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(h)],
        "bh": [0.0] * h,
        "Wout": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(out_dim)],
        "bout": [0.0] * out_dim,
    }

def make_ff_params(rng, in_dim=IN_DIM * WIN, h=HIDDEN, out_dim=4):
    si, sh = 1.0 / math.sqrt(in_dim), 1.0 / math.sqrt(h)
    return {
        "W1": [[rng.gauss(0, si) for _ in range(in_dim)] for _ in range(h)],
        "b1": [0.0] * h,
        "W2": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(out_dim)],
        "b2": [0.0] * out_dim,
    }

def flatten_params(p):
    out = []
    for k in sorted(p.keys()):
        v = p[k]
        if isinstance(v[0], list):
            for row in v: out.extend(row)
        else: out.extend(v)
    return out

def unflatten_params(vec, template):
    out, idx = {}, 0
    for k in sorted(template.keys()):
        v = template[k]
        if isinstance(v[0], list):
            rows = []
            for row in v:
                n = len(row)
                rows.append(vec[idx:idx + n]); idx += n
            out[k] = rows
        else:
            n = len(v)
            out[k] = vec[idx:idx + n]; idx += n
    return out

def rnn_step(p, x, h_prev):
    h = [math.tanh(p["bh"][i] + dot(p["Win"][i], x) + dot(p["Wh"][i], h_prev)) for i in range(HIDDEN)]
    return h, [p["bout"][o] + dot(p["Wout"][o], h) for o in range(4)]

def rnn_logits_from_h(p, h):
    return [p["bout"][o] + dot(p["Wout"][o], h) for o in range(4)]

def ff_forward(p, x_win):
    h = [math.tanh(p["b1"][i] + dot(p["W1"][i], x_win)) for i in range(HIDDEN)]
    return h, [p["b2"][o] + dot(p["W2"][o], h) for o in range(4)]

def sample_shifts(rng, condition):
    if condition == "P0_static": return set(), 0.25, 0.0
    if condition == "P1_rare": return ({rng.randint(18, 22)} if rng.random() < 0.7 else set()), 0.25, 0.0
    k = rng.choice([1, 2, 3])
    steps = set()
    while len(steps) < k: steps.add(rng.randint(5, 34))
    return steps, 0.40, 0.20

def run_ep(p, kind, seed, ep, cond, collect=False):
    rng = random.Random(seed * 10000 + ep)
    shift_steps, obs_noise, lag_prob = sample_shifts(rng, cond)
    r, c = 2, 2
    food = (rng.randrange(GRID), rng.randrange(GRID))
    if food == (r, c): food = (0, 0)
    gain, prev_obs, prev_dist, prev_act, prev_ate = 1.0, (0.0, 0.0), abs(food[0]-r)+abs(food[1]-c), 0, 0.0
    h = [0.0]*HIDDEN
    wbuf = [[0.0]*IN_DIM for _ in range(WIN)]
    col, hp, trace = 0, 100.0, []
    for t in range(40):
        if t in shift_steps: gain *= -1.0
        raw = ((food[0]-r)*gain + rng.gauss(0, obs_noise), (food[1]-c)*gain + rng.gauss(0, obs_noise))
        obs = prev_obs if rng.random() < lag_prob else raw
        prev_obs = raw
        cd = abs(food[0]-r)+abs(food[1]-c)
        x = [obs[0], obs[1]] + [1.0 if i == prev_act else 0.0 for i in range(4)] + [float(cd-prev_dist), prev_ate]
        if kind == "FF_window4":
            wbuf = wbuf[1:] + [x]
            h, logits = ff_forward(p, [v for row in wbuf for v in row])
        else:
            h, logits = rnn_step(p, x, h)
        act = max(range(4), key=lambda i: logits[i])
        if collect: trace.append((list(h), gain, act))
        prev_dist, prev_act = cd, act
        mr, mc = ACTIONS[act]
        r, c = min(GRID-1, max(0, r+mr)), min(GRID-1, max(0, c+mc))
        hp -= 2.5; prev_ate = 0.0
        if (r, c) == food:
            col += 1; hp = min(100.0, hp+20.0); food = ((food[0]+2)%GRID, (food[1]+1)%GRID); prev_ate = 1.0
        if hp <= 0: break
    return min(1.0, col/10.0), trace

def evolve(seed, cond, kind="RNN_evolved", gens=6, pop=8, sigma=0.25, lr=0.18):
    rng = random.Random(seed)
    tmpl = make_ff_params(rng) if kind == "FF_window4" else make_rnn_params(rng)
    theta = flatten_params(tmpl)
    dim = len(theta)
    for g in range(gens):
        noises, rewards = [], []
        for _ in range(pop // 2):
            eps = [rng.gauss(0, 1.0) for _ in range(dim)]
            for sgn in (1.0, -1.0):
                pc = unflatten_params([theta[i] + sgn*sigma*eps[i] for i in range(dim)], tmpl)
                rsum = sum(run_ep(pc, kind, seed*100+g, ep, cond)[0] for ep in range(2)) / 2.0
                noises.append([sgn*e for e in eps]); rewards.append(rsum)
        mr, sr = statistics.mean(rewards), statistics.pstdev(rewards) + 1e-6
        adv = [(r-mr)/sr for r in rewards]
        scale = lr / (len(rewards) * sigma)
        for i in range(dim):
            theta[i] += scale * sum(a * ns[i] for a, ns in zip(adv, noises))
    return unflatten_params(theta, tmpl)

def fit_probe(trace, shuffle=False, rng=None):
    if shuffle and rng:
        labels = [g for _, g, _ in trace]; rng.shuffle(labels)
        pos = [h for (h, _, _), l in zip(trace, labels) if l > 0]
        neg = [h for (h, _, _), l in zip(trace, labels) if l < 0]
    else:
        pos = [h for h, g, _ in trace if g > 0]
        neg = [h for h, g, _ in trace if g < 0]
    if not pos or not neg: return [1.0/math.sqrt(HIDDEN)]*HIDDEN, 0.0, 0.0
    mp = [statistics.mean(v[i] for v in pos) for i in range(HIDDEN)]
    mn = [statistics.mean(v[i] for v in neg) for i in range(HIDDEN)]
    w = normalize([mp[i]-mn[i] for i in range(HIDDEN)])
    return w, dot(mp, w), dot(mn, w)

def eval_agent(p, kind, seed, cond, shuffle=False):
    rng = random.Random(seed + 5555)
    ta = []
    for ep in range(4): ta.extend(run_ep(p, kind, seed+10000, ep, cond, True)[1])
    w, mp, mn = fit_probe(ta, shuffle, rng)
    th = 0.5*(mp+mn)
    scores, tb = [], []
    for ep in range(4):
        sc, tr = run_ep(p, kind, seed+20000, ep, cond, True)
        scores.append(sc); tb.extend(tr)
    if not tb: return {"task_score": 0.0, "S_track": 0.5, "dT_cf_patch": 0.0, "dT_cf_rand": 0.0}
    s_tr = sum(1 for h, g, _ in tb if (1.0 if dot(h, w) >= th else -1.0) == g) / len(tb)
    rdirs = [normalize([rv[i]-dot(rv, w)*w[i] for i in range(HIDDEN)]) for rv in [[rng.gauss(0,1) for _ in range(HIDDEN)] for _ in range(10)]]
    fw, fr = 0, 0
    if kind != "FF_window4":
        for h, g, act in tb:
            d = (mn if g > 0 else mp) - dot(h, w)
            if max(range(4), key=lambda i: rnn_logits_from_h(p, [h[i]+d*w[i] for i in range(HIDDEN)])[i]) != act: fw += 1
            for rd in rdirs:
                if max(range(4), key=lambda i: rnn_logits_from_h(p, [h[i]+d*rd[i] for i in range(HIDDEN)])[i]) != act: fr += 1
        dtw, dtr = fw/len(tb), fr/(len(tb)*len(rdirs))
    else:
        dtw, dtr = 0.0, 0.0
    return {"task_score": round(statistics.mean(scores),4), "S_track": round(s_tr,4), "dT_cf_patch": round(dtw,4), "dT_cf_rand": round(dtr,4)}

seeds = list(range(1000, 1030))
out = {"mode": "confirm_sandbox", "n_seeds": len(seeds), "conditions": {}}
for cond in ["P0_static", "P1_rare", "P2_frequent_ood"]:
    cr = {"RNN_evolved": [], "FF_window4": [], "RNN_random": [], "Probe_shuffled": []}
    for s in seeds:
        rp = evolve(s, cond, "RNN_evolved")
        fp = evolve(s, cond, "FF_window4")
        randp = make_rnn_params(random.Random(s+77777))
        cr["RNN_evolved"].append({"seed": s, **eval_agent(rp, "RNN_evolved", s, cond)})
        cr["FF_window4"].append({"seed": s, **eval_agent(fp, "FF_window4", s, cond)})
        cr["RNN_random"].append({"seed": s, **eval_agent(randp, "RNN_random", s, cond)})
        cr["Probe_shuffled"].append({"seed": s, **eval_agent(rp, "RNN_evolved", s, cond, True)})
    out["conditions"][cond] = cr

with open("level2_confirm_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

# Print summary
for cond in ["P0_static", "P1_rare", "P2_frequent_ood"]:
    print(f"\n=== {cond} ===")
    for r in ["RNN_evolved", "FF_window4", "RNN_random", "Probe_shuffled"]:
        rows = out["conditions"][cond][r]
        parts = []
        for m in ["task_score", "S_track", "dT_cf_patch", "dT_cf_rand"]:
            vs = [x[m] for x in rows]
            lo, hi = bootstrap_ci_mean(vs, n_boot=500)
            parts.append(f"{m}={statistics.mean(vs):.3f} [{lo:.3f};{hi:.3f}]")
        print(f"  {r:<15}: " + " | ".join(parts))

dp2 = [x["dT_cf_patch"] - x["dT_cf_rand"] for x in out["conditions"]["P2_frequent_ood"]["RNN_evolved"]]
dp0 = [x["dT_cf_patch"] - x["dT_cf_rand"] for x in out["conditions"]["P0_static"]["RNN_evolved"]]
inter = [a - b for a, b in zip(dp2, dp0)]
print("\nPRIMARY CRITERION:")
print("  delta_P2 :", f"{statistics.mean(dp2):.4f}", bootstrap_ci_mean(dp2))
print("  delta_P0 :", f"{statistics.mean(dp0):.4f}", bootstrap_ci_mean(dp0))
print("  P2 - P0  :", f"{statistics.mean(inter):.4f}", bootstrap_ci_mean(inter))import random, statistics, json, math

# 1. Run null_check_level2.py logic
def bootstrap_ci_mean(vals, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    means = [statistics.mean(rng.choice(vals) for _ in range(n)) for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]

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
    print(f"Null simulation ({n_trials} trials, n={n_seeds}): FPR = {fpr:.4f} -> {'PASS' if fpr < 0.05 else 'FAIL'}")

run_null_simulation()

# 2. Run a fast confirmatory-style Level 2 experiment (n=30 seeds: 1000..1029)
#    Using slightly fewer generations for sandbox runtime while keeping full protocol
GRID = 5
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
HIDDEN = 16
IN_DIM = 8
WIN = 4

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(sum(x * x for x in a))
def normalize(a):
    n = norm(a)
    return [x / n for x in a] if n > 1e-12 else [0.0] * len(a)

def make_rnn_params(rng, in_dim=IN_DIM, h=HIDDEN, out_dim=4):
    si, sh = 1.0 / math.sqrt(in_dim), 1.0 / math.sqrt(h)
    return {
        "Win": [[rng.gauss(0, si) for _ in range(in_dim)] for _ in range(h)],
        "Wh": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(h)],
        "bh": [0.0] * h,
        "Wout": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(out_dim)],
        "bout": [0.0] * out_dim,
    }

def make_ff_params(rng, in_dim=IN_DIM * WIN, h=HIDDEN, out_dim=4):
    si, sh = 1.0 / math.sqrt(in_dim), 1.0 / math.sqrt(h)
    return {
        "W1": [[rng.gauss(0, si) for _ in range(in_dim)] for _ in range(h)],
        "b1": [0.0] * h,
        "W2": [[rng.gauss(0, sh) for _ in range(h)] for _ in range(out_dim)],
        "b2": [0.0] * out_dim,
    }

def flatten_params(p):
    out = []
    for k in sorted(p.keys()):
        v = p[k]
        if isinstance(v[0], list):
            for row in v: out.extend(row)
        else: out.extend(v)
    return out

def unflatten_params(vec, template):
    out, idx = {}, 0
    for k in sorted(template.keys()):
        v = template[k]
        if isinstance(v[0], list):
            rows = []
            for row in v:
                n = len(row)
                rows.append(vec[idx:idx + n]); idx += n
            out[k] = rows
        else:
            n = len(v)
            out[k] = vec[idx:idx + n]; idx += n
    return out

def rnn_step(p, x, h_prev):
    h = [math.tanh(p["bh"][i] + dot(p["Win"][i], x) + dot(p["Wh"][i], h_prev)) for i in range(HIDDEN)]
    return h, [p["bout"][o] + dot(p["Wout"][o], h) for o in range(4)]

def rnn_logits_from_h(p, h):
    return [p["bout"][o] + dot(p["Wout"][o], h) for o in range(4)]

def ff_forward(p, x_win):
    h = [math.tanh(p["b1"][i] + dot(p["W1"][i], x_win)) for i in range(HIDDEN)]
    return h, [p["b2"][o] + dot(p["W2"][o], h) for o in range(4)]

def sample_shifts(rng, condition):
    if condition == "P0_static": return set(), 0.25, 0.0
    if condition == "P1_rare": return ({rng.randint(18, 22)} if rng.random() < 0.7 else set()), 0.25, 0.0
    k = rng.choice([1, 2, 3])
    steps = set()
    while len(steps) < k: steps.add(rng.randint(5, 34))
    return steps, 0.40, 0.20

def run_ep(p, kind, seed, ep, cond, collect=False):
    rng = random.Random(seed * 10000 + ep)
    shift_steps, obs_noise, lag_prob = sample_shifts(rng, cond)
    r, c = 2, 2
    food = (rng.randrange(GRID), rng.randrange(GRID))
    if food == (r, c): food = (0, 0)
    gain, prev_obs, prev_dist, prev_act, prev_ate = 1.0, (0.0, 0.0), abs(food[0]-r)+abs(food[1]-c), 0, 0.0
    h = [0.0]*HIDDEN
    wbuf = [[0.0]*IN_DIM for _ in range(WIN)]
    col, hp, trace = 0, 100.0, []
    for t in range(40):
        if t in shift_steps: gain *= -1.0
        raw = ((food[0]-r)*gain + rng.gauss(0, obs_noise), (food[1]-c)*gain + rng.gauss(0, obs_noise))
        obs = prev_obs if rng.random() < lag_prob else raw
        prev_obs = raw
        cd = abs(food[0]-r)+abs(food[1]-c)
        x = [obs[0], obs[1]] + [1.0 if i == prev_act else 0.0 for i in range(4)] + [float(cd-prev_dist), prev_ate]
        if kind == "FF_window4":
            wbuf = wbuf[1:] + [x]
            h, logits = ff_forward(p, [v for row in wbuf for v in row])
        else:
            h, logits = rnn_step(p, x, h)
        act = max(range(4), key=lambda i: logits[i])
        if collect: trace.append((list(h), gain, act))
        prev_dist, prev_act = cd, act
        mr, mc = ACTIONS[act]
        r, c = min(GRID-1, max(0, r+mr)), min(GRID-1, max(0, c+mc))
        hp -= 2.5; prev_ate = 0.0
        if (r, c) == food:
            col += 1; hp = min(100.0, hp+20.0); food = ((food[0]+2)%GRID, (food[1]+1)%GRID); prev_ate = 1.0
        if hp <= 0: break
    return min(1.0, col/10.0), trace

def evolve(seed, cond, kind="RNN_evolved", gens=6, pop=8, sigma=0.25, lr=0.18):
    rng = random.Random(seed)
    tmpl = make_ff_params(rng) if kind == "FF_window4" else make_rnn_params(rng)
    theta = flatten_params(tmpl)
    dim = len(theta)
    for g in range(gens):
        noises, rewards = [], []
        for _ in range(pop // 2):
            eps = [rng.gauss(0, 1.0) for _ in range(dim)]
            for sgn in (1.0, -1.0):
                pc = unflatten_params([theta[i] + sgn*sigma*eps[i] for i in range(dim)], tmpl)
                rsum = sum(run_ep(pc, kind, seed*100+g, ep, cond)[0] for ep in range(2)) / 2.0
                noises.append([sgn*e for e in eps]); rewards.append(rsum)
        mr, sr = statistics.mean(rewards), statistics.pstdev(rewards) + 1e-6
        adv = [(r-mr)/sr for r in rewards]
        scale = lr / (len(rewards) * sigma)
        for i in range(dim):
            theta[i] += scale * sum(a * ns[i] for a, ns in zip(adv, noises))
    return unflatten_params(theta, tmpl)

def fit_probe(trace, shuffle=False, rng=None):
    if shuffle and rng:
        labels = [g for _, g, _ in trace]; rng.shuffle(labels)
        pos = [h for (h, _, _), l in zip(trace, labels) if l > 0]
        neg = [h for (h, _, _), l in zip(trace, labels) if l < 0]
    else:
        pos = [h for h, g, _ in trace if g > 0]
        neg = [h for h, g, _ in trace if g < 0]
    if not pos or not neg: return [1.0/math.sqrt(HIDDEN)]*HIDDEN, 0.0, 0.0
    mp = [statistics.mean(v[i] for v in pos) for i in range(HIDDEN)]
    mn = [statistics.mean(v[i] for v in neg) for i in range(HIDDEN)]
    w = normalize([mp[i]-mn[i] for i in range(HIDDEN)])
    return w, dot(mp, w), dot(mn, w)

def eval_agent(p, kind, seed, cond, shuffle=False):
    rng = random.Random(seed + 5555)
    ta = []
    for ep in range(4): ta.extend(run_ep(p, kind, seed+10000, ep, cond, True)[1])
    w, mp, mn = fit_probe(ta, shuffle, rng)
    th = 0.5*(mp+mn)
    scores, tb = [], []
    for ep in range(4):
        sc, tr = run_ep(p, kind, seed+20000, ep, cond, True)
        scores.append(sc); tb.extend(tr)
    if not tb: return {"task_score": 0.0, "S_track": 0.5, "dT_cf_patch": 0.0, "dT_cf_rand": 0.0}
    s_tr = sum(1 for h, g, _ in tb if (1.0 if dot(h, w) >= th else -1.0) == g) / len(tb)
    rdirs = [normalize([rv[i]-dot(rv, w)*w[i] for i in range(HIDDEN)]) for rv in [[rng.gauss(0,1) for _ in range(HIDDEN)] for _ in range(10)]]
    fw, fr = 0, 0
    if kind != "FF_window4":
        for h, g, act in tb:
            d = (mn if g > 0 else mp) - dot(h, w)
            if max(range(4), key=lambda i: rnn_logits_from_h(p, [h[i]+d*w[i] for i in range(HIDDEN)])[i]) != act: fw += 1
            for rd in rdirs:
                if max(range(4), key=lambda i: rnn_logits_from_h(p, [h[i]+d*rd[i] for i in range(HIDDEN)])[i]) != act: fr += 1
        dtw, dtr = fw/len(tb), fr/(len(tb)*len(rdirs))
    else:
        dtw, dtr = 0.0, 0.0
    return {"task_score": round(statistics.mean(scores),4), "S_track": round(s_tr,4), "dT_cf_patch": round(dtw,4), "dT_cf_rand": round(dtr,4)}

seeds = list(range(1000, 1030))
out = {"mode": "confirm_sandbox", "n_seeds": len(seeds), "conditions": {}}
for cond in ["P0_static", "P1_rare", "P2_frequent_ood"]:
    cr = {"RNN_evolved": [], "FF_window4": [], "RNN_random": [], "Probe_shuffled": []}
    for s in seeds:
        rp = evolve(s, cond, "RNN_evolved")
        fp = evolve(s, cond, "FF_window4")
        randp = make_rnn_params(random.Random(s+77777))
        cr["RNN_evolved"].append({"seed": s, **eval_agent(rp, "RNN_evolved", s, cond)})
        cr["FF_window4"].append({"seed": s, **eval_agent(fp, "FF_window4", s, cond)})
        cr["RNN_random"].append({"seed": s, **eval_agent(randp, "RNN_random", s, cond)})
        cr["Probe_shuffled"].append({"seed": s, **eval_agent(rp, "RNN_evolved", s, cond, True)})
    out["conditions"][cond] = cr

with open("level2_confirm_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

# Print summary
for cond in ["P0_static", "P1_rare", "P2_frequent_ood"]:
    print(f"\n=== {cond} ===")
    for r in ["RNN_evolved", "FF_window4", "RNN_random", "Probe_shuffled"]:
        rows = out["conditions"][cond][r]
        parts = []
        for m in ["task_score", "S_track", "dT_cf_patch", "dT_cf_rand"]:
            vs = [x[m] for x in rows]
            lo, hi = bootstrap_ci_mean(vs, n_boot=500)
            parts.append(f"{m}={statistics.mean(vs):.3f} [{lo:.3f};{hi:.3f}]")
        print(f"  {r:<15}: " + " | ".join(parts))

dp2 = [x["dT_cf_patch"] - x["dT_cf_rand"] for x in out["conditions"]["P2_frequent_ood"]["RNN_evolved"]]
dp0 = [x["dT_cf_patch"] - x["dT_cf_rand"] for x in out["conditions"]["P0_static"]["RNN_evolved"]]
inter = [a - b for a, b in zip(dp2, dp0)]
print("\nPRIMARY CRITERION:")
print("  delta_P2 :", f"{statistics.mean(dp2):.4f}", bootstrap_ci_mean(dp2))
print("  delta_P0 :", f"{statistics.mean(dp0):.4f}", bootstrap_ci_mean(dp0))
print("  P2 - P0  :", f"{statistics.mean(inter):.4f}", bootstrap_ci_mean(inter))
