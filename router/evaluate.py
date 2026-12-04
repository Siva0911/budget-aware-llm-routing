"""Budgeted evaluation runs, paired bootstrap CIs, efficiency metrics and figures."""
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .budget import BudgetState, schedule_rates
from .policies import oracle_escalations
from .reward import stream_rewards
from .simulate import run_stream

matplotlib.use("Agg")  # save figures without a screen


def router_overhead_s(router, X, n=300):
    st = BudgetState(0.3, 30, 100)
    t0 = time.perf_counter()
    for x in X[np.arange(n) % len(X)]:
        router.decide(x, st)
    return (time.perf_counter() - t0) / n


def run_test(routers, df, X, n_orderings=config.N_TEST_ORDERINGS):
    """Every router sees the same ordering and budgets in each (schedule, ordering) run.
    Returns the per-run table, per-question accuracy, per-schedule per-question accuracy and
    per-question reward (each averaged over runs). df needs add_escalation_cost()."""
    schedules = list(config.SCHEDULES)
    S, L, n = df["small_correct"].to_numpy(), df["large_correct"].to_numpy(), len(df)
    cost, sample_cost = df["esc_cost"].to_numpy(), df["sample_cost"].to_numpy()
    small_lat, large_lat = df["small_latency"].to_numpy(), df["large_latency"].to_numpy()
    flops_small = 2 * config.MODEL_PARAMS["small"] * df["small_tokens"].to_numpy()
    flops_large = 2 * config.MODEL_PARAMS["large"] * df["large_tokens"].to_numpy()
    flops_sample = 2 * config.MODEL_PARAMS["small"] * df["sample_tokens"].to_numpy()
    names = list(routers) + ["oracle"]
    overhead = {k: router_overhead_s(r, X) for k, r in routers.items()}
    overhead["oracle"] = 0.0
    statics = {k: r.static_scores(X) for k, r in routers.items()}
    # Sampled answers count everywhere: compute, reward and latency (one after another).
    samples = {k: r.samples_used(X) for k, r in routers.items()}
    samples["oracle"] = np.zeros(n)
    kept = {k: df[r.kept_col].to_numpy() for k, r in routers.items()}
    kept["oracle"] = S
    runs, per_q, per_q_reward = [], {k: np.zeros(n) for k in names}, {k: np.zeros(n) for k in names}
    per_sched = {s: {k: np.zeros(n) for k in names} for s in schedules}
    for sched in schedules:
        for o in range(n_orderings):
            rng = np.random.default_rng(config.SEED + 1000 + o)
            order = rng.permutation(n)
            rates = schedule_rates(sched, n, rng)
            q_rate = np.empty(n)
            q_rate[order] = [rates[p // config.BLOCK_SIZE] for p in range(n)]
            for name in names:
                esc = (oracle_escalations(order, rates, S, L) if name == "oracle"
                       else run_stream(routers[name], X, S, L, order, rates, static=statics[name]))
                correct = np.where(esc, L, kept[name])
                reward = stream_rewards(esc, order, rates, kept[name], L, cost, samples[name] * sample_cost)
                per_q[name] += correct
                per_q_reward[name] += reward
                per_sched[sched][name] += correct
                latency = small_lat * (1 + samples[name]) + esc * large_lat + overhead[name]
                flops = flops_small + samples[name] * flops_sample + esc * flops_large
                rec = {"policy": name, "schedule": sched, "ordering": o, "reward": reward.mean(),
                       "accuracy": correct.mean(),
                       "escalation_rate": esc.mean(), "samples_per_q": samples[name].mean(),
                       "mean_latency_s": latency.mean(), "tflops_per_q": flops.mean() / 1e12}
                for r in config.BUDGET_LEVELS:
                    m = q_rate == r
                    if m.any():
                        rec[f"acc@{int(r * 100)}%"] = correct[m].mean()
                runs.append(rec)
    total = len(schedules) * n_orderings
    per_q = {k: v / total for k, v in per_q.items()}
    per_q_reward = {k: v / total for k, v in per_q_reward.items()}
    per_sched = {s: {k: v / n_orderings for k, v in d.items()} for s, d in per_sched.items()}
    return pd.DataFrame(runs), per_q, per_sched, per_q_reward


def paired_bootstrap(a, b):
    """Resample questions; a and b are per-question means (correctness or reward) of two
    policies. Differences are reported x100 (percentage points for accuracy)."""
    d = a - b
    picks = np.random.default_rng(config.SEED).integers(0, len(d), size=(config.N_BOOTSTRAP, len(d)))
    boots = d[picks].mean(1)
    lo, hi = np.quantile(boots, [(1 - config.CI_LEVEL) / 2, (1 + config.CI_LEVEL) / 2])
    return {"diff_pp": 100 * d.mean(), "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
            "p_le_0": float((boots <= 0).mean())}


def verdict(test, margin_pp):
    if test["ci_low_pp"] >= margin_pp:
        return "SUPPORTED"
    if test["ci_high_pp"] < margin_pp:
        return f"NOT SUPPORTED (below {margin_pp:g} pp)"
    return f"INCONCLUSIVE (CI contains {margin_pp:g} pp)"


def h4_verdict(test, cheaper):
    """H4: no detectable accuracy loss (the CI contains 0) at lower compute."""
    if not cheaper:
        return "NOT SUPPORTED (not cheaper)"
    if test["ci_low_pp"] <= 0 <= test["ci_high_pp"]:
        return "SUPPORTED (no detectable loss, lower compute)"
    if test["ci_high_pp"] < 0:
        return "NOT SUPPORTED (less accurate)"
    return "SUPPORTED (more accurate, lower compute)"


def summarize(runs, df):
    cols = [c for c in runs.columns if c not in ("policy", "schedule", "ordering")]
    s = runs.groupby("policy")[cols].mean()
    acc_s, acc_l = df["small_correct"].mean(), df["large_correct"].mean()
    s["quality_retention"] = s["accuracy"] / acc_l
    s["gap_recovered"] = (s["accuracy"] - acc_s) / max(acc_l - acc_s, 1e-9)
    s["large_calls_saved"] = 1 - s["escalation_rate"]
    s["time_saved"] = 1 - s["mean_latency_s"] / df["large_latency"].mean()
    s["meets_85"] = (s["accuracy"] >= config.EFFICIENCY_TARGET) & (s["quality_retention"] >= config.EFFICIENCY_TARGET)
    s["meets_95_retention"] = s["quality_retention"] >= config.RETENTION_TARGET
    return s.sort_values("accuracy", ascending=False)


def deferral_curve(scores, S, L, points=101):
    """Unbudgeted accuracy vs escalation rate when the top-scored questions go first."""
    cum = np.concatenate([[0.0], np.cumsum((L - S)[np.argsort(-scores, kind="stable")])])
    ks = np.linspace(0, len(S), points).round().astype(int)
    return ks / len(S), S.mean() + cum[ks] / len(S)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparison(table, path, baseline):
    t = table.sort_values("diff_pp")
    colors = ["#2c7a57" if lo > 0 else "#b3413a" if hi < 0 else "#8a96a6"
              for lo, hi in zip(t.ci_low_pp, t.ci_high_pp)]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(t))))
    ax.barh(t.router, t.diff_pp, color=colors,
            xerr=[t.diff_pp - t.ci_low_pp, t.ci_high_pp - t.diff_pp], capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"accuracy vs {baseline} (percentage points, 95% CI)")
    save_figure(fig, path)


def plot_cost(summary, path, large_point):
    """Accuracy against compute per question for every router, with the large model on everything."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for group, marker in (("threshold", "o"), ("two_stage", "s"), ("yue", "^")):
        t = summary[summary.index.str.startswith(group)]
        ax.scatter(t.tflops_per_q, 100 * t.accuracy, marker=marker, label=group)
    ax.scatter(*large_point, marker="*", s=120, color="black", label="large model on everything")
    ax.set_xlabel("Compute per question (TFLOPs)")
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.legend(fontsize=8)
    save_figure(fig, path)


def plot_curves(curves, path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, (x, y) in curves.items():
        ax.plot(100 * x, 100 * y, label=name, ls="--" if name == "oracle" else "-")
    for r in config.BUDGET_LEVELS:
        ax.axvline(100 * r, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("Escalation rate (%)")
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.legend(fontsize=8)
    save_figure(fig, path)
