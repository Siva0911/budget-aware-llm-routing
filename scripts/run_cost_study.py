"""How cheap can consistency get? Sampling costs more than the large model, so this tests fewer
samples and sampling only some questions, all from the saved answers (no GPU).

    python scripts/run_cost_study.py --stage val
    python scripts/run_cost_study.py --stage test        # once, after the design freeze

On validation it tries every two-stage setting. On test it builds only the frozen one
(config.FINAL_K, config.FINAL_SHARE). For that router, hypotheses.csv has H4 (against Yue's rule
at 5 samples), the 2 pp bar against the free threshold router, and the comparison with the
large model on every question (Dr. Sultan, Nov 11).

For k = 1 ... 5 sampled answers it builds:
  threshold_k<k>            our threshold router on the proposal's signals plus consistency
  threshold_vote_k<k>       the same, but it keeps the majority answer instead of the greedy one
  yue_k<k>                  Yue et al.'s rule with k samples (keeps the majority answer)
  two_stage_k<k>_<share>    samples only the <share>% least confident questions and keeps the
                            majority answer on those; the rest keep the greedy answer and use the
                            free signals alone. This is the part that is new compared with Yue.
  two_stage_temp_k<k>_<share>  the same, but the first stage also reads the temperature signal
                            (if scripts/temperature_signals.py has run), and so does threshold_free_temp.
Plus threshold_free, which reads no samples. Compute, reward and latency all count the samples.
Writes results/cost/<stage>/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import config
from router.evaluate import h4_verdict, paired_bootstrap, plot_cost, run_test, summarize, verdict
from router.features import FAMILIES, PROPOSAL_SIGNALS, Standardizer, load_frames
from router.paper_baselines import SignalRouter
from router.policies import ThresholdRouter, TwoStageRouter
from router.simulate import tune_cutoffs


def sample_table(df, ks):
    """How well each signal spots a wrong small answer at each k, and the accuracy of the
    majority answer on its own (no large model at all)."""
    wrong = 1 - df.small_correct
    return pd.DataFrame([{"k": k, "auroc_agree": roc_auc_score(wrong, -df[f"agree_k{k}"]),
                          "auroc_vote": roc_auc_score(wrong, -df[f"vote_k{k}"]),
                          "majority_accuracy": df[f"vote_correct_k{k}"].mean(),
                          "sample_tflops": 2 * config.MODEL_PARAMS["small"] * k * df.sample_tokens.mean() / 1e12}
                         for k in ks])


def build_routers(frames, X, cols, ks, stage, gates):
    """Every router, tuned on validation. `gates` maps a name tag to the free signals the
    two-stage routers use to pick which questions to sample. The two-stage routers add a column
    to `frames` that says, question by question, whether the kept answer is right."""
    train, val = frames["train"], frames["val"]
    S = train.small_correct.to_numpy()

    def idx(names):
        return [cols.index(c) for c in names]

    routers = {}
    for tag, gate in gates.items():
        cheap = ThresholdRouter(idx(gate)).fit(X["train"], S)
        p_cheap = 1.0 - cheap.static_scores(X["train"])
        routers[f"threshold_free{tag}"] = cheap
        for k in ks:
            signals = idx(gate + [f"agree_k{k}", f"distinct_k{k}"])
            vote = ThresholdRouter(signals + idx([f"vote_k{k}"])).fit(X["train"], train[f"vote_correct_k{k}"])
            vote.kept_col, vote.k = f"vote_correct_k{k}", k
            if not tag:  # the routers that sample every question, built once
                full = ThresholdRouter(signals).fit(X["train"], S)
                yue = SignalRouter(idx([f"vote_k{k}"]), f"yue_k{k}")
                yue.kept_col = f"vote_correct_k{k}"
                full.k = yue.k = k
                routers.update({f"threshold_k{k}": full, f"threshold_vote_k{k}": vote, f"yue_k{k}": yue})
            # Validation tries every setting. The test run builds only the frozen one.
            if stage == "test":
                shares = [config.FINAL_SHARE] if k == config.FINAL_K else []
            else:
                shares = config.TWO_STAGE_SHARES
            for share in shares:
                two = TwoStageRouter(cheap, vote, np.quantile(p_cheap, share), k)
                two.kept_col = f"kept{tag}_{k}_{int(100 * share)}"
                for split in {"val", stage}:
                    d = frames[split]
                    d[two.kept_col] = np.where(two.unsure(X[split]), d[f"vote_correct_k{k}"], d.small_correct)
                routers[f"two_stage{tag}_k{k}_{int(100 * share)}"] = two
    for r in routers.values():
        tune_cutoffs(r, X["val"], val[r.kept_col].to_numpy(), val.large_correct.to_numpy(), val.esc_cost.to_numpy())
    return routers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--orderings", type=int, default=config.N_TEST_ORDERINGS)
    args = ap.parse_args()
    out = config.RESULTS_DIR / "cost" / args.stage
    out.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.stage, embeddings=False)
    train, evald = frames["train"], frames[args.stage]
    ks = [k for k in config.SAMPLE_COUNTS if f"agree_k{k}" in train and f"agree_k{k}" in evald]
    if not ks:
        raise SystemExit("no sampled answers saved: run scripts/consistency.py first")

    temp = FAMILIES["temperature"]
    gates = {"": PROPOSAL_SIGNALS}
    if all(c in d and d[c].notna().mean() > 0.9 for c in temp for d in (train, evald)):
        gates["_temp"] = PROPOSAL_SIGNALS + temp
    else:
        print("temperature signal not computed: two-stage routers use the free signals only")
    cols = list(gates.get("_temp", PROPOSAL_SIGNALS)) + [f"{s}_k{k}" for k in ks for s in ("agree", "distinct", "vote")]
    scaler = Standardizer(cols).fit(train)
    X = {split: scaler.transform(d) for split, d in frames.items()}
    routers = build_routers(frames, X, cols, ks, args.stage, gates)

    runs, per_q, _, per_q_reward = run_test(routers, evald, X[args.stage], n_orderings=args.orderings)
    summary = summarize(runs, evald)
    summary.to_csv(out / "summary.csv")
    samples = sample_table(evald, ks)
    samples.to_csv(out / "sample_counts.csv", index=False)
    large_acc = evald.large_correct.mean()
    large_tflops = 2 * config.MODEL_PARAMS["large"] * evald.large_tokens.mean() / 1e12
    plot_cost(summary, out / "accuracy_vs_compute.png", (large_tflops, 100 * large_acc))

    # The large model on every question, with no budget: right exactly when the large model is.
    per_q["large_everything"] = evald.large_correct.to_numpy(float)
    bases = ["threshold_free"] + [f"yue_k{k}" for k in ks] + ["large_everything"]
    tests = pd.DataFrame([{"a": a, "b": b, **paired_bootstrap(per_q[a], per_q[b])}
                          for a in routers for b in bases if a != b])
    tests.to_csv(out / "paired_tests.csv", index=False)

    print("\nSignal strength by number of samples:\n" + samples.round(3).to_string(index=False))
    print("\n" + summary[["accuracy", "reward", "escalation_rate", "samples_per_q", "tflops_per_q",
                          "acc@10%", "acc@30%", "acc@50%"]].round(4).to_string())
    print(f"\nLarge model on every question, no budget: accuracy {large_acc:.4f}, {large_tflops:.2f} TFLOPs")
    print("\nTwo-stage routers against Yue's rule at the same or higher compute (accuracy, pp):")
    tflops = summary.tflops_per_q
    for t in tests.itertuples():
        if t.a.startswith("two_stage") and t.b.startswith("yue") and tflops[t.b] >= tflops[t.a]:
            print(f"  {t.a} ({tflops[t.a]:.2f}) vs {t.b} ({tflops[t.b]:.2f}): {t.diff_pp:+.2f} "
                  f"[{t.ci_low_pp:.2f}, {t.ci_high_pp:.2f}] -> {verdict(t._asdict(), 0.0)}")

    # H4: the frozen two-stage setting against Yue's rule with every sample (k = 5).
    final = f"two_stage_k{config.FINAL_K}_{int(100 * config.FINAL_SHARE)}"
    yue = f"yue_k{max(ks)}"
    bar = 100 * config.H2_MARGIN
    tflops = dict(tflops, large_everything=large_tflops)
    rows = []
    for name, b in [("H4", yue), (f"beats threshold by {bar:g} pp", "threshold_free"),
                    ("matches large model", "large_everything")]:
        r = tests[(tests.a == final) & (tests.b == b)].iloc[0].to_dict()
        cheaper = tflops[final] < tflops[b]
        # H4 and the large model: no detectable loss for less compute. The threshold: beat it by the bar.
        result = verdict(r, bar) if b == "threshold_free" else h4_verdict(r, cheaper)
        r.update(hypothesis=name, tflops_a=tflops[final], tflops_b=tflops[b], verdict=result)
        rows.append(r)
        print(f"\n{name}: {final} ({tflops[final]:.2f} TFLOPs) vs {b} ({tflops[b]:.2f} TFLOPs): "
              f"{r['diff_pp']:+.2f} pp [{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}] -> {result}")
    # Does the temperature signal pick better questions to sample? Same setting, other first stage.
    final_temp = final.replace("two_stage", "two_stage_temp")
    if final_temp in per_q:
        r = {"a": final_temp, "b": final, **paired_bootstrap(per_q[final_temp], per_q[final])}
        r.update(hypothesis="temperature in the first stage", tflops_a=tflops[final_temp],
                 tflops_b=tflops[final], verdict=verdict(r, 0.0))
        rows.append(r)
        print(f"\ntemperature in the first stage: {final_temp} ({tflops[final_temp]:.2f} TFLOPs) vs {final} "
              f"({tflops[final]:.2f} TFLOPs): {r['diff_pp']:+.2f} pp [{r['ci_low_pp']:.2f}, "
              f"{r['ci_high_pp']:.2f}] -> {r['verdict']}")
    pd.DataFrame(rows).to_csv(out / "hypotheses.csv", index=False)
    if args.stage == "val":
        print("Validation numbers are optimistic: the cut-offs were tuned on this split.")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
