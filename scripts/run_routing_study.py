"""RQ2 (the proposal): does LinUCB with budget pacing beat a fixed threshold by >= 2 pp,
and does it do better with the adviser's signal combination than with the proposal's four?

    python scripts/run_routing_study.py --stage val
    python scripts/run_routing_study.py --stage val --signals proposal_v1 combo_free all
    python scripts/run_routing_study.py --stage test        # once, after the design freeze

For every signal set it builds: a fixed prior-work rule (keep the small answer when
P(small correct) >= 0.85, not tuned), threshold (kappa = 0), threshold + pacing, LinUCB,
LinUCB on length signals only (the proposal's "remove uncertainty" ablation) and LinUCB with
budget features in its context (the proposal's literal wording), and gbt (gradient-boosted trees
on the same signals instead of the logistic model). Signal sets that read sampled answers keep the
majority answer of the samples when they don't escalate, and read its vote share. Plus always-small,
first-come (escalates each block's first questions), random and the hindsight oracle, and the four closest papers' own rules with
their own way of setting the threshold (router/paper_baselines.py). Writes results/routing/<stage>/.

LinUCB learns from the weighted reward in router/reward.py. Every router's cut-offs are tuned
for accuracy (ROUTER_TUNE_OBJECTIVE=reward tunes for the reward instead). Sampled answers count
in compute, reward and latency. Paired tests are reported for both accuracy (H2 is stated in
accuracy) and reward.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import config, paper_baselines
from router.evaluate import (deferral_curve, paired_bootstrap, plot_comparison, plot_curves,
                             run_test, summarize, verdict)
from router.features import FAMILIES, Standardizer, available_families, load_frames, samples_needed
from router.policies import AlwaysSmall, FirstCome, LinUCBRouter, RandomRouter, ThresholdRouter
from router.scorers import Scorer, ScorerRouter, resolve_signal_set
from router.simulate import train_linucb, tune_cutoffs

FIXED = f"threshold_fixed{int(100 * config.FIXED_CONFIDENCE)}"


def build_routers(sets, papers, cols, X, train):
    """Every router, trained on train. Rate-matched paper rules also get their cut-offs here."""
    S, L, C = train.small_correct.to_numpy(), train.large_correct.to_numpy(), train.esc_cost.to_numpy()
    Xtr = X["train"]

    def idx(names):
        return [cols.index(c) for c in names]

    def linucb(signal_idx, kept=S, budget_in_context=False):
        return train_linucb(LinUCBRouter(len(signal_idx), signal_idx, budget_in_context=budget_in_context),
                            Xtr, kept, L, C)

    routers = {"always_small": AlwaysSmall(), "first_come": FirstCome(), "random": RandomRouter()}
    for name, signals in sets.items():
        i, k = idx(signals), samples_needed(signals)
        # With samples, the answer kept is the majority answer (it is right more often than the first).
        kept_col = f"vote_correct_k{k}" if k else "small_correct"
        kept = train[kept_col].to_numpy()
        fixed = ThresholdRouter(i).fit(Xtr, kept)
        fixed.cutoffs = {r: 1.0 - config.FIXED_CONFIDENCE for r in config.BUDGET_LEVELS}
        built = {f"{FIXED}[{name}]": fixed,
                 f"threshold[{name}]": ThresholdRouter(i).fit(Xtr, kept),
                 f"threshold_pacing[{name}]": ThresholdRouter(i).fit(Xtr, kept),
                 f"gbt[{name}]": ScorerRouter(Scorer("gbt", "small").fit(Xtr[:, i], kept, L), i, f"gbt[{name}]"),
                 f"linucb[{name}]": linucb(i, kept),
                 f"linucb_budget_context[{name}]": linucb(i, kept, budget_in_context=True)}
        for r in built.values():
            r.k, r.kept_col = k, kept_col
        routers.update(built)
    routers["linucb_length_only"] = linucb(idx(FAMILIES["length"]))
    for name, rule in papers.items():
        r = paper_baselines.build(name, idx(rule["cols"]), Xtr, S)
        r.k = samples_needed(rule["cols"])
        if rule["threshold"] == "rate":
            paper_baselines.calibrate_to_rate(r, X["val"])
        routers[f"paper[{name}]"] = r
    return routers


def tune_routers(routers, papers, X_val, val):
    """Tune cut-offs on validation. Returns what was picked, for tuning.json."""
    L, C = val.large_correct.to_numpy(), val.esc_cost.to_numpy()
    tuning = {}
    for name, r in routers.items():
        if name in ("always_small", "first_come", "random") or name.startswith(FIXED):
            continue
        if name.startswith("paper[") and papers[name[6:-1]]["threshold"] != "tuned":
            tuning[name] = {"kappa": 0.0, "cutoffs": r.cutoffs, "objective": "match budget rate"}
            continue
        kappas = (0.0,) if name.startswith(("threshold[", "paper[", "gbt[")) else config.PACING_KAPPAS
        tuning[name] = tune_cutoffs(r, X_val, val[r.kept_col].to_numpy(), L, C, kappas=kappas)
        print(f"tuned {name:36s} kappa={tuning[name]['kappa']:.2f}")
    return tuning


def comparisons(set_names, papers):
    """The (a, b, question) pairs to test."""
    pairs = []
    for name in set_names:
        pairs += [(f"threshold[{name}]", f"{FIXED}[{name}]", "tuned vs fixed prior-work threshold"),
                  (f"gbt[{name}]", f"threshold[{name}]", "trees vs logistic"),
                  (f"linucb[{name}]", f"threshold[{name}]", "H2"),
                  (f"linucb[{name}]", f"threshold_pacing[{name}]", "learning beyond pacing"),
                  (f"threshold_pacing[{name}]", f"threshold[{name}]", "pacing alone"),
                  (f"linucb[{name}]", f"linucb_budget_context[{name}]", "budget as feature"),
                  (f"linucb[{name}]", "linucb_length_only", "uncertainty signals")]
    for paper in papers:
        for name in set_names:
            pairs.append((f"threshold[{name}]", f"paper[{paper}]", "ours vs paper rule"))
    first = set_names[0]
    for other in set_names[1:]:
        pairs += [(f"linucb[{other}]", f"linucb[{first}]", "better signals (LinUCB)"),
                  (f"threshold[{other}]", f"threshold[{first}]", "better signals (threshold)")]
    return pairs


def paired_tests(pairs, per_q, per_sched, per_q_reward):
    """Accuracy and reward over all schedules, and accuracy within each schedule."""
    rows = []
    for a, b, question in pairs:
        pair = {"a": a, "b": b, "question": question}
        rows.append({**pair, "metric": "accuracy", "schedule": "all", **paired_bootstrap(per_q[a], per_q[b])})
        rows.append({**pair, "metric": "reward", "schedule": "all",
                     **paired_bootstrap(per_q_reward[a], per_q_reward[b])})
        for s, d in per_sched.items():
            rows.append({**pair, "metric": "accuracy", "schedule": s, **paired_bootstrap(d[a], d[b])})
    return pd.DataFrame(rows)


def save_figures(routers, table, base, X, S, L, out):
    plot_comparison(table, out / "figures" / "routers_vs_baseline.png", base)
    curves = {k: deferral_curve(r.static_scores(X), S, L)
              for k, r in routers.items() if k.startswith(("threshold[", "linucb["))}
    curves["oracle"] = deferral_curve((1 - S) * L + 1e-9 * np.arange(len(S))[::-1], S, L)
    plot_curves(curves, out / "figures" / "accuracy_vs_escalation.png")


def print_verdicts(overall, set_names, papers):
    print()
    for name in set_names:
        pair = overall[(overall.a == f"linucb[{name}]") & (overall.b == f"threshold[{name}]")]
        h = pair[pair.metric == "accuracy"].iloc[0]
        g = pair[pair.metric == "reward"].iloc[0]
        print(f"H2 with {name}: {h.diff_pp:+.2f} pp [{h.ci_low_pp:.2f}, {h.ci_high_pp:.2f}] -> "
              f"{verdict(h, 100 * config.H2_MARGIN)}; any improvement -> {verdict(h, 0.0)}; "
              f"reward {g.diff_pp:+.2f} [{g.ci_low_pp:.2f}, {g.ci_high_pp:.2f}] -> {verdict(g, 0.0)}")
    if papers:
        print("\nOur threshold router vs each paper's own rule (accuracy, pp):")
        rows = overall[(overall.question == "ours vs paper rule") & (overall.metric == "accuracy")]
        for _, t in rows.iterrows():
            print(f"  {t.a} vs {t.b}: {t.diff_pp:+.2f} [{t.ci_low_pp:.2f}, {t.ci_high_pp:.2f}] -> {verdict(t, 0.0)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--signals", nargs="+", default=["proposal_v1", "combo_free"])
    ap.add_argument("--orderings", type=int, default=config.N_TEST_ORDERINGS)
    args = ap.parse_args()
    out = config.RESULTS_DIR / "routing" / args.stage
    (out / "figures").mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.stage)
    train, val, evald = frames["train"], frames["val"], frames[args.stage]
    print(f"reward weights: accuracy {config.W_ACCURACY}, compute {config.W_COMPUTE}, "
          f"budget {config.W_BUDGET}; cut-offs tuned for {config.TUNE_OBJECTIVE}")
    families = [f for f in available_families(train) if f in available_families(evald)]
    sets = {name: resolve_signal_set(name, train, families) for name in args.signals}
    for signals in sets.values():
        k = samples_needed(signals)
        if k:  # the majority answer's vote share, for the routers that keep that answer
            signals.append(f"vote_k{k}")
    for name, signals in sets.items():
        print(f"signal set {name}: {len(signals)} signals")

    have = [c for c in train.columns[train.notna().mean() > 0.9] if c in evald.columns]
    papers = paper_baselines.available_rules(have)
    missing = sorted(set(paper_baselines.PAPER_RULES) - set(papers))
    if missing:
        print(f"paper rules skipped (signals not computed): {missing}")
    cols = sorted({c for signals in sets.values() for c in signals} | set(FAMILIES["length"])
                  | {c for rule in papers.values() for c in rule["cols"]})
    scaler = Standardizer(cols).fit(train)
    X = {split: scaler.transform(d) for split, d in frames.items()}

    routers = build_routers(sets, papers, cols, X, train)
    tuning = tune_routers(routers, papers, X["val"], val)
    (out / "tuning.json").write_text(json.dumps(tuning, indent=2))

    runs, per_q, per_sched, per_q_reward = run_test(routers, evald, X[args.stage], n_orderings=args.orderings)
    runs.to_csv(out / "runs.csv", index=False)
    summary = summarize(runs, evald)
    summary.to_csv(out / "summary.csv")
    print("\n" + summary[["accuracy", "reward", "escalation_rate", "tflops_per_q", "quality_retention",
                          "gap_recovered", "meets_95_retention"]].round(4).to_string())

    set_names = list(sets)
    tests = paired_tests(comparisons(set_names, papers), per_q, per_sched, per_q_reward)
    tests.to_csv(out / "paired_tests.csv", index=False)
    overall = tests[tests.schedule == "all"]
    print("\nPaired differences (x100: pp for accuracy, reward points for reward; 95% bootstrap CI):")
    print(overall.drop(columns=["schedule"]).round(3).to_string(index=False))

    base = f"threshold[{set_names[0]}]"
    table = pd.DataFrame([{"router": k, **paired_bootstrap(per_q[k], per_q[base])} for k in per_q])
    save_figures(routers, table, base, X[args.stage], evald.small_correct.to_numpy(),
                 evald.large_correct.to_numpy(), out)
    print_verdicts(overall, set_names, papers)
    if args.stage == "val":
        print("Validation numbers are optimistic: the cut-offs were tuned on this split.")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
