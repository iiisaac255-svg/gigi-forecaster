#!/usr/bin/env python3
"""Calibration backtest (simulation) for gigi-forecaster.

No resolved-question community predictions are visible without auth, and the
bot has no scored history yet, so this simulates the documented LLM failure
mode: logit-space overconfidence (slope > 1) + per-run noise + a shared
per-question bias (all runs read the same evidence bundle). It compares
aggregation/calibration variants on log loss + Brier over many synthetic
questions, across several overconfidence/noise regimes, so the chosen
parameters are robust rather than tuned to one regime.

Variants (binary):
  raw_median      median of 3 runs, no shrinkage
  shrink_0.9      old production: median -> logit shrink 0.9, clamp 1-99%
  shrink_0.8/0.7  stronger fixed shrinkage
  mean_shrink_0.8 mean of runs (linear pool) -> shrink 0.8
  dispersion      median -> shrink factor 0.85 - 0.35*spread(logit runs),
                  floored at 0.45: disagreeing runs = more uncertainty
  dispersion_mean mean pool + dispersion shrinkage

MC: median-per-option+renorm+5% uniform (old) vs mean pool + 5% uniform.
Numeric: percentile monotonicity failure rate, old raise vs repair.
"""
import math
import random
import statistics

random.seed(20261222)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1 - p))


def shrink(p, f):
    p = min(0.995, max(0.005, p))
    return min(0.99, max(0.01, sigmoid(logit(p) * f)))


def variants(runs):
    med = statistics.median(runs)
    mean = statistics.mean(runs)
    spread = max(logit(r) for r in runs) - min(logit(r) for r in runs)
    f_disp = max(0.45, 0.85 - 0.12 * spread)
    return {
        "raw_median": med,
        "shrink_0.9_old": shrink(med, 0.9),
        "shrink_0.8": shrink(med, 0.8),
        "shrink_0.7": shrink(med, 0.7),
        "mean_shrink_0.8": shrink(mean, 0.8),
        "dispersion_median": shrink(med, f_disp),
        "dispersion_mean": shrink(mean, f_disp),
    }


def run_binary(n=60000):
    regimes = [  # (overconfidence slope, shared bias sd, run noise sd)
        (1.15, 0.4, 0.5), (1.3, 0.6, 0.6), (1.5, 0.8, 0.8), (1.0, 0.5, 0.6),
    ]
    totals = {}
    for slope, bias_sd, noise_sd in regimes:
        scores = {}
        for _ in range(n // len(regimes)):
            # true prob: mixture of near-base-rate and clearer questions
            p_true = sigmoid(random.gauss(0, 1.4))
            y = 1 if random.random() < p_true else 0
            bias = random.gauss(0, bias_sd)
            runs = [sigmoid(slope * logit(p_true) + bias
                            + random.gauss(0, noise_sd)) for _ in range(3)]
            for name, p in variants(runs).items():
                p = min(0.999, max(0.001, p))
                ll = -(y * math.log(p) + (1 - y) * math.log(1 - p))
                br = (p - y) ** 2
                a, b, c = scores.get(name, (0, 0, 0))
                scores[name] = (a + ll, b + br, c + 1)
        print(f"regime slope={slope} bias_sd={bias_sd} noise_sd={noise_sd}")
        for name, (ll, br, c) in sorted(scores.items(),
                                         key=lambda kv: kv[1][0]):
            print(f"  {name:20s} logloss={ll/c:.4f} brier={br/c:.4f}")
            a, b, cc = totals.get(name, (0, 0, 0))
            totals[name] = (a + ll, b + br, cc + c)
    print("OVERALL (all regimes)")
    for name, (ll, br, c) in sorted(totals.items(), key=lambda kv: kv[1][0]):
        print(f"  {name:20s} logloss={ll/c:.4f} brier={br/c:.4f}")


def run_mc(n=30000, k=4):
    scores = {"median_old": 0.0, "mean_pool": 0.0, "mean_pool_shrink": 0.0}
    for _ in range(n):
        logits = [random.gauss(0, 1.2) for _ in range(k)]
        exps = [math.exp(x) for x in logits]
        p_true = [e / sum(exps) for e in exps]
        y = random.choices(range(k), weights=p_true)[0]
        runs = []
        for _ in range(3):
            noisy = [1.3 * x + random.gauss(0, 0.6) for x in logits]
            e = [math.exp(x) for x in noisy]
            runs.append([v / sum(e) for v in e])
        med = [statistics.median(r[i] for r in runs) for i in range(k)]
        mean = [statistics.mean(r[i] for r in runs) for i in range(k)]
        for name, probs, mix in (("median_old", med, 0.05),
                                 ("mean_pool", mean, 0.05),
                                 ("mean_pool_shrink", mean, 0.10)):
            tot = sum(probs)
            probs = [(1 - mix) * p / tot + mix / k for p in probs]
            scores[name] += -math.log(max(1e-9, probs[y]))
    print(f"MC k={k}")
    for name, ll in sorted(scores.items(), key=lambda kv: kv[1]):
        print(f"  {name:20s} logloss={ll/n:.4f}")


def repair_percentiles(pct):
    """Enforce strictly increasing percentiles (min gap = 0.1% of span)."""
    keys = sorted(pct)
    vals = [pct[k] for k in keys]
    span = max(vals) - min(vals)
    gap = max(abs(span) * 0.001, 1e-9)
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + gap
    return dict(zip(keys, vals))


def run_numeric(n=20000):
    old_fail = new_fail = 0
    for _ in range(n):
        center, scale = random.gauss(100, 30), abs(random.gauss(20, 10))
        # production takes the median of 3 runs per percentile
        pct = {p: statistics.median(
                   center + scale * z + random.gauss(0, scale * 0.35)
                   for _ in range(3))
               for p, z in ((10, -1.28), (20, -0.84), (40, -0.25),
                            (60, 0.25), (80, 0.84), (90, 1.28))}
        vals = [pct[p] for p in sorted(pct)]
        if any(b <= a for a, b in zip(vals, vals[1:])):
            old_fail += 1
        fixed = repair_percentiles(pct)
        fvals = [fixed[p] for p in sorted(fixed)]
        if any(b <= a for a, b in zip(fvals, fvals[1:])):
            new_fail += 1
    print(f"numeric monotonicity: old raise-on-fail {old_fail}/{n} "
          f"({old_fail/n:.1%}) questions lost; repair fails {new_fail}/{n}")


if __name__ == "__main__":
    run_binary()
    run_mc()
    run_numeric()
