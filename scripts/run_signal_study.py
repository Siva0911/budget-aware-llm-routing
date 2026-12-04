"""RQ1 and RQ3 (adviser's direction): which signals make the best routing score, and does
a trained non-linear scorer beat the linear one?

    python scripts/run_signal_study.py --stage val
    python scripts/run_signal_study.py --stage test        # once, after the design freeze

1. Signal ranking: AUROC of each signal for "small answer wrong" and "escalation helps" (train)
2. Prior-work baselines: one router per earlier paper's signal set
3. Best combination: forward selection over signal families on train CV, over all families
   (combo_selected) and over zero-cost families only (combo_free)
4. Learned scorers: logistic / GBT / MLP x targets small / gain / helps
All routers use the same decision rule with kappa = 0 (pacing is RQ2's question) and are
compared with the proposal's four-signal router by paired bootstrap, on accuracy and on the
weighted reward (router/reward.py). Cut-offs are tuned for accuracy. Writes results/signals/<stage>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import config
from router.evaluate import paired_bootstrap, plot_comparison, run_test, summarize, verdict
from router.features import (FAMILIES, FAMILY_INFO, PRIOR_SETS, available_families, family_columns,
                             load_frames, samples_needed)
from router.scorers import (MODEL_KINDS, TARGETS, Scorer, ScorerRouter, families_of,
                            forward_select, free_families)
from router.simulate import tune_cutoffs

BASELINE = "proposal_v1"


def signal_ranking(df, cols):
    S, L = df.small_correct.to_numpy(), df.large_correct.to_numpy()
    helps, rows = (1 - S) * L, []
    for c in cols:
        x = df[c].to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < 20 or np.nanstd(x) == 0 or len(set(S[ok])) < 2 or len(set(helps[ok])) < 2:
            continue
        a1, a2 = roc_auc_score(1 - S[ok], x[ok]), roc_auc_score(helps[ok], x[ok])
        rows.append({"signal": c, "family": next(f for f, fc in FAMILIES.items() if c in fc),
                     "auroc_small_wrong": max(a1, 1 - a1), "auroc_escalation_helps": max(a2, 1 - a2)})
    return pd.DataFrame(rows).sort_values("auroc_small_wrong", ascending=False)


def extra_tflops(df, cols):
    used, t = set(families_of(cols)), 0.0
    if used & {"self_verification", "query_embedding", "response_embedding"}:
        t += 2 * config.MODEL_PARAMS["small"] * df["extra_prefill_tokens"].mean()
    if "consistency" in used:
        t += 2 * config.MODEL_PARAMS["small"] * df["extra_gen_tokens"].mean()
    return t / 1e12


def router_configs(families, cols, paths, learned):
    """name -> (columns, model kind, target, group)."""
    selected, selected_free = paths["all"][-1]["families"], paths["free"][-1]["families"]
    configs = {n: (c, "logistic", "small", "prior work") for n, c in PRIOR_SETS.items() if set(c) <= set(cols)}
    configs["combo_selected"] = (family_columns(selected), "logistic", "small", "combination")
    configs["combo_free"] = (family_columns(selected_free), "logistic", "small", "combination")
    configs["all_signals"] = (cols, "logistic", "small", "combination")
    if "consistency" in families:
        configs["proposal_plus_consistency"] = (PRIOR_SETS["proposal_v1"] + FAMILIES["consistency"],
                                                "logistic", "small", "combination")
    if "temperature" in families:
        configs["proposal_plus_temperature"] = (PRIOR_SETS["proposal_v1"] + FAMILIES["temperature"],
                                                "logistic", "small", "combination")
    if learned:
        for kind in MODEL_KINDS:
            for target in TARGETS:
                if (kind, target) != ("logistic", "small"):
                    configs[f"all_{kind}_{target}"] = (cols, kind, target, "learned")
        for kind in ("gbt", "mlp"):
            configs[f"free_{kind}_gain"] = (family_columns(free_families(families)), kind, "gain", "learned")
            configs[f"combo_free_{kind}_gain"] = (family_columns(selected_free), kind, "gain", "learned")
    return configs


def build_routers(configs, cols, X, train, val, evald):
    """Fit and tune every router. Returns the routers and a description of each."""
    S, L = train.small_correct.to_numpy(), train.large_correct.to_numpy()
    routers, meta = {}, {}
    for name, (signals, kind, target, group) in configs.items():
        i = [cols.index(c) for c in signals]
        r = ScorerRouter(Scorer(kind, target).fit(X["train"][:, i], S, L), i, name)
        tune_cutoffs(r, X["val"], val.small_correct.to_numpy(), val.large_correct.to_numpy(), val.esc_cost.to_numpy())
        r.k = samples_needed(signals)
        routers[name] = r
        used = families_of(signals)
        meta[name] = {"group": group, "model": kind, "target": target, "n_signals": len(signals),
                      "families": ", ".join(used),
                      "extra_cost": ", ".join(sorted({FAMILY_INFO[f][1] for f in used} - {"free"})) or "none",
                      "extra_tflops_per_q": extra_tflops(evald, signals)}
    return routers, meta


def test_hypotheses(summ, meta, per_q, per_q_reward):
    """H1: best free combination vs the best prior-work signal set.
    H3: best learned scorer vs the best free combination."""
    prior = [p for p in PRIOR_SETS if p in meta]
    best_prior = max(prior, key=lambda p: summ.loc[p, "accuracy"])
    tests = [("H1", "combo_free", best_prior)]
    learned = [n for n in meta if meta[n]["group"] == "learned"]
    if learned:
        tests.append(("H3", max(learned, key=lambda n: summ.loc[n, "accuracy"]), "combo_free"))
    rows = []
    for name, a, b in tests:
        rows.append({"hypothesis": name, "metric": "accuracy", "a": a, "b": b, **paired_bootstrap(per_q[a], per_q[b])})
        rows.append({"hypothesis": name, "metric": "reward", "a": a, "b": b,
                     **paired_bootstrap(per_q_reward[a], per_q_reward[b])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--orderings", type=int, default=config.N_TEST_ORDERINGS)
    ap.add_argument("--no-learned", action="store_true", help="skip step 4")
    args = ap.parse_args()
    out = config.RESULTS_DIR / "signals" / args.stage
    (out / "figures").mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.stage)
    train, val, evald = frames["train"], frames["val"], frames[args.stage]
    families = [f for f in available_families(train) if f in available_families(evald)]
    print(f"signal families available: {families}")
    missing = [f for f in FAMILIES if f not in families]
    if missing:
        print(f"not computed (run their GPU step, e.g. scripts/extra_signals.py or scripts/temperature_signals.py): {missing}")
    cols = family_columns(families)
    X = {split: d[cols].to_numpy(float) for split, d in frames.items()}

    ranking = signal_ranking(train, cols)
    ranking.to_csv(out / "signal_ranking.csv", index=False)
    print("\nTop signals (train AUROC):\n" + ranking.head(12).round(3).to_string(index=False))

    S, L = train.small_correct.to_numpy(), train.large_correct.to_numpy()
    paths = {"all": forward_select(train, families, S, L),
             "free": forward_select(train, free_families(families), S, L)}
    for label, path in paths.items():
        print(f"\nForward selection, {label} families (train CV):")
        for p in path:
            print(f"  + {p['added']:20s} -> {100 * p['cv_acc']:.2f}%")

    configs = router_configs(families, cols, paths, learned=not args.no_learned)
    routers, meta = build_routers(configs, cols, X, train, val, evald)
    print(f"\nbuilt {len(routers)} routers; evaluating...")

    runs, per_q, _, per_q_reward = run_test(routers, evald, X[args.stage], n_orderings=args.orderings)
    runs.to_csv(out / "runs.csv", index=False)
    summ = summarize(runs, evald)

    rows = []
    for n in routers:
        reward_test = paired_bootstrap(per_q_reward[n], per_q_reward[BASELINE])
        rows.append({"router": n, **meta[n], "reward": summ.loc[n, "reward"],
                     "accuracy": summ.loc[n, "accuracy"],
                     "escalation_rate": summ.loc[n, "escalation_rate"],
                     **paired_bootstrap(per_q[n], per_q[BASELINE]),
                     **{f"reward_{k}": v for k, v in reward_test.items()}})
    table = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    table.to_csv(out / "router_comparison.csv", index=False)
    plot_comparison(table, out / "figures" / "router_comparison.png", BASELINE)
    (out / "selection_path.json").write_text(json.dumps(paths, indent=2))

    hyp = test_hypotheses(summ, meta, per_q, per_q_reward)
    hyp.to_csv(out / "hypotheses.csv", index=False)

    show = ["router", "group", "model", "target", "n_signals", "accuracy", "reward", "diff_pp", "ci_low_pp",
            "ci_high_pp", "reward_diff_pp", "extra_cost"]
    print(f"\nRouters on {args.stage} (accuracy difference vs {BASELINE}, pp, 95% CI; reward difference x100):")
    print(table[show].round(4).to_string(index=False))
    print(f"\nOracle accuracy: {summ.loc['oracle', 'accuracy']:.4f}")
    for _, h in hyp.iterrows():
        print(f"{h.hypothesis} ({h.metric}): {h.a} vs {h.b}: {h.diff_pp:+.2f} [{h.ci_low_pp:.2f}, "
              f"{h.ci_high_pp:.2f}] -> {verdict(h, 0.0)}")
    if args.stage == "val":
        print("Validation numbers are optimistic: the cut-offs were tuned on this split.")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
