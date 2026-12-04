"""Dr. Sultan's Oct 22 question: of the questions the router does NOT escalate, how many does the
small model get wrong, and what do the signals look like on those missed errors?

    python scripts/run_error_analysis.py --stage val
    python scripts/run_error_analysis.py --stage val --signals proposal_v1 proposal_plus_consistency
    python scripts/run_error_analysis.py --stage val --objective accuracy   # Oct 7 tuning

For each signal set, a threshold router is trained on train and its cut-offs tuned on val (the same
router as in the routing study). Then, on the stage split:
  budget_table.csv        per budget: escalated, kept, wrong among kept, errors missed, wasted escalations
  confidence_buckets.csv  share of questions and of errors above P(small correct) = 0.80 / 0.85 / 0.90 / 0.95
  calibration.csv         predicted P(small correct) vs actual accuracy, in ten bins
  signal_profile.csv      mean of every signal for: small right / wrong and escalated / wrong and kept
  kept_separation.csv     among the questions the router keeps, how well each signal alone separates
                          the wrong answers from the right ones (AUROC; 0.5 = can't tell them apart)
  missed_<signal set>.csv every missed error with the question, both answers and all signals,
                          for reading by hand
  threshold_sweep.csv     no budget: for a fixed rule "keep the small answer when P(small correct)
                          >= t", t = 0.50 ... 0.99, the share escalated, wrong among kept, errors
                          caught, escalations wasted and accuracy. Shows whether moving the
                          threshold can fix the missed errors, and what it costs.
Profiles and lists use the 30% budget. Writes results/errors/<stage>_<objective>/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import config
from router.data import load_split
from router.features import Standardizer, available_families, family_columns, load_frames
from router.generate import read_cache
from router.policies import ThresholdRouter
from router.scorers import resolve_signal_set
from router.simulate import threshold_stream, tune_cutoffs

PROFILE_BUDGET = 0.3
N_ORDERINGS = 20
LENGTH_COLS = ("q_len", "resp_len")  # stored as log(1 + tokens)


def percent(part, whole):
    return 100 * part / max(whole, 1e-9)


def escalation_frequency(router, score, rate):
    """Share of N_ORDERINGS constant-budget runs in which each question is escalated."""
    rng = np.random.default_rng(config.SEED + 7)
    n, freq = len(score), np.zeros(len(score))
    for _ in range(N_ORDERINGS):
        freq += threshold_stream(score, router.cutoffs, rng.permutation(n),
                                 [rate] * int(np.ceil(n / config.BLOCK_SIZE)))
    return freq / N_ORDERINGS


def budget_row(set_name, rate, keep_above, f, S, L):
    wrong, kept = 1 - S, 1 - f
    return {"signal_set": set_name, "budget": rate, "keep_if_p_above": keep_above,
            "escalated_pct": 100 * f.mean(), "kept_pct": 100 * kept.mean(),
            "wrong_among_kept_pct": percent((kept * wrong).sum(), kept.sum()),
            "errors_missed_pct": percent((kept * wrong).sum(), wrong.sum()),
            "fixable_missed_pct": percent((kept * wrong * L).sum(), (wrong * L).sum()),
            "wasted_escalations_pct": percent((f * S).sum(), f.sum())}


def bucket_rows(set_name, p_ok, S):
    wrong, rows = 1 - S, []
    for t in (0.80, 0.85, 0.90, 0.95):
        m = p_ok > t
        rows.append({"signal_set": set_name, "p_above": t, "questions_pct": 100 * m.mean(),
                     "wrong_within_pct": 100 * wrong[m].mean() if m.any() else np.nan,
                     "share_of_all_errors_pct": percent((wrong * m).sum(), wrong.sum())})
    return rows


def sweep_rows(set_name, p_ok, S, L):
    wrong, rows = 1 - S, []
    for t in np.round(np.arange(0.50, 1.00, 0.01), 2):
        esc = p_ok < t
        kept = ~esc
        rows.append({"signal_set": set_name, "keep_if_p_at_least": t, "escalated_pct": 100 * esc.mean(),
                     "wrong_among_kept_pct": 100 * wrong[kept].mean() if kept.any() else 0.0,
                     "errors_caught_pct": percent((wrong * esc).sum(), wrong.sum()),
                     "wasted_escalations_pct": percent((S * esc).sum(), esc.sum()),
                     "accuracy_pct": 100 * np.where(esc, L, S).mean()})
    return rows


def calibration_rows(set_name, p_ok, S):
    bins = pd.qcut(p_ok, 10, duplicates="drop")
    return [{"signal_set": set_name, "bin": str(b), "n": len(g),
             "mean_predicted": g.p.mean(), "actual_accuracy": g.S.mean()}
            for b, g in pd.DataFrame({"p": p_ok, "S": S}).groupby(bins, observed=True)]


def separation_rows(set_name, raw, columns, kept_mask, wrong):
    """Among the kept questions, how well each signal alone tells wrong answers from right ones."""
    y, rows = wrong[kept_mask], []
    for c in columns:
        x = raw[c].to_numpy(float)[kept_mask]
        ok = np.isfinite(x)
        if ok.sum() > 20 and len(set(y[ok])) == 2 and np.nanstd(x[ok]) > 0:
            a = roc_auc_score(y[ok], x[ok])
            rows.append({"signal_set": set_name, "signal": c, "auroc_wrong_vs_right_among_kept": max(a, 1 - a),
                         "kept_wrong_mean": np.nanmean(x[ok][y[ok] == 1]),
                         "kept_right_mean": np.nanmean(x[ok][y[ok] == 0])})
    return rows


def write_missed(path, missed, stage, cols):
    q = {r["id"]: r["question"] for r in load_split(stage)}
    small = {r["id"]: r for r in read_cache("small", stage)}
    large = {r["id"]: r for r in read_cache("large", stage)}
    m = missed[["id", "p_small_correct", "escalation_freq", "large_correct"] + cols].copy()
    m.insert(1, "question", m.id.map(q))
    m.insert(2, "gold", m.id.map(lambda i: small[i]["gold"]))
    m.insert(3, "small_pred", m.id.map(lambda i: small[i]["pred"]))
    m.insert(4, "large_pred", m.id.map(lambda i: large[i]["pred"]))
    m["small_cut_off"] = m.id.map(lambda i: small[i]["n_gen_tokens"] >= config.MAX_NEW_TOKENS)
    m["small_response"] = m.id.map(lambda i: small[i]["response"])
    m.sort_values("p_small_correct", ascending=False).to_csv(path, index=False)


def analyse_signal_set(set_name, cols, frames, stage, objective, profile_cols, tables, out):
    """Fill `tables` with this signal set's rows and write its list of missed errors."""
    train, val, ev = frames["train"], frames["val"], frames[stage]
    S, L = ev.small_correct.to_numpy(), ev.large_correct.to_numpy()
    wrong = 1 - S
    scaler = Standardizer(cols).fit(train)
    router = ThresholdRouter().fit(scaler.transform(train), train.small_correct.to_numpy())
    tune_cutoffs(router, scaler.transform(val), val.small_correct.to_numpy(), val.large_correct.to_numpy(),
                 val.esc_cost.to_numpy(), objective=objective)
    score = router.static_scores(scaler.transform(ev))
    p_ok = 1 - score
    keep_above = {k: round(1 - v, 3) for k, v in router.cutoffs.items()}
    print(f"\n== {set_name} ({len(cols)} signals): keeps the small answer when P(small correct) > "
          + ", ".join(f"{100 * v:.0f}% at {int(100 * k)}% budget" for k, v in keep_above.items()))

    freqs = {rate: escalation_frequency(router, score, rate) for rate in config.BUDGET_LEVELS}
    for rate, f in freqs.items():
        tables["budget"].append(budget_row(set_name, rate, keep_above[rate], f, S, L))
    tables["buckets"] += bucket_rows(set_name, p_ok, S)
    tables["sweep"] += sweep_rows(set_name, p_ok, S, L)
    tables["calibration"] += calibration_rows(set_name, p_ok, S)

    f = freqs[PROFILE_BUDGET]
    group = np.where(S == 1, "small right", np.where(f >= 0.5, "wrong, escalated (caught)", "wrong, kept (missed)"))
    raw = ev[profile_cols].copy()
    for c in LENGTH_COLS:
        if c in raw:
            raw[c] = np.expm1(raw[c])
    raw["p_small_correct"] = p_ok
    profile = raw.groupby(group).mean().T
    profile.insert(0, "signal_set", set_name)
    tables["profile"].append(profile.reset_index(names="signal"))
    tables["separation"] += separation_rows(set_name, raw, profile_cols + ["p_small_correct"], f < 0.5, wrong)

    counts = pd.Series(group).value_counts().to_dict()
    print(f"   at {int(100 * PROFILE_BUDGET)}% budget, kept in most orders: {counts}; "
          f"average over {N_ORDERINGS} orders: {((1 - f) * wrong).sum():.1f} errors missed")
    missed = ev.assign(p_small_correct=p_ok, escalation_freq=f)[group == "wrong, kept (missed)"]
    write_missed(out / f"missed_{set_name}.csv", missed, stage, profile_cols)
    print(f"   {len(missed)} missed errors in missed_{set_name}.csv "
          f"(large model right on {int(missed.large_correct.sum())})")


def save_and_print(tables, out):
    budget, buckets = pd.DataFrame(tables["budget"]), pd.DataFrame(tables["buckets"])
    budget.round(2).to_csv(out / "budget_table.csv", index=False)
    buckets.round(2).to_csv(out / "confidence_buckets.csv", index=False)
    pd.DataFrame(tables["calibration"]).round(3).to_csv(out / "calibration.csv", index=False)
    sweep = pd.DataFrame(tables["sweep"]).round(2)
    sweep.to_csv(out / "threshold_sweep.csv", index=False)
    pd.concat(tables["profile"]).round(4).to_csv(out / "signal_profile.csv", index=False)
    separation = pd.DataFrame(tables["separation"]).sort_values(
        ["signal_set", "auroc_wrong_vs_right_among_kept"], ascending=[True, False])
    separation.round(3).to_csv(out / "kept_separation.csv", index=False)

    print("\nBudget table:")
    print(budget.drop(columns="keep_if_p_above").round(1).to_string(index=False))
    print("\nConfidence buckets (how many errors sit above a fixed confidence threshold):")
    print(buckets.round({"questions_pct": 1, "wrong_within_pct": 1, "share_of_all_errors_pct": 1}).to_string(index=False))
    print("\nThreshold sweep, no budget (keep the small answer when P(small correct) >= t):")
    print(sweep[sweep.keep_if_p_at_least.isin([0.6, 0.7, 0.8, 0.85, 0.9, 0.95])].to_string(index=False))
    print(f"\nSignals that best separate wrong from right among the KEPT answers ({int(100 * PROFILE_BUDGET)}% budget):")
    for name, g in separation.groupby("signal_set", sort=False):
        top = g.head(5).itertuples()
        print(f"  {name}: " + ", ".join(f"{r.signal} {r.auroc_wrong_vs_right_among_kept:.2f}" for r in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--signals", nargs="+", default=["proposal_v1", "combo_free"])
    ap.add_argument("--objective", choices=["reward", "accuracy"], default=config.TUNE_OBJECTIVE,
                    help="what the cut-offs are tuned for")
    args = ap.parse_args()
    out = config.RESULTS_DIR / "errors" / f"{args.stage}_{args.objective}"
    out.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.stage)
    train, ev = frames["train"], frames[args.stage]
    families = [f for f in available_families(train) if f in available_families(ev)]
    wrong = 1 - ev.small_correct.to_numpy()
    L = ev.large_correct.to_numpy()
    print(f"{args.stage}: n={len(ev)}, small wrong {100 * wrong.mean():.1f}% ({int(wrong.sum())}), "
          f"fixable (small wrong, large right) {100 * (wrong * L).mean():.1f}% ({int((wrong * L).sum())}), "
          f"both wrong {100 * (wrong * (1 - L)).mean():.1f}%")
    print(f"cut-offs tuned for {args.objective}")

    profile_cols = family_columns([f for f in families if not f.endswith("embedding")])
    tables = {"budget": [], "buckets": [], "sweep": [], "calibration": [], "profile": [], "separation": []}
    for set_name in args.signals:
        cols = resolve_signal_set(set_name, train, families)
        if not set(cols) <= set(ev.columns) or ev[cols].isna().mean().mean() > 0.1:
            print(f"skipping {set_name}: its signals were not computed")
            continue
        analyse_signal_set(set_name, cols, frames, args.stage, args.objective, profile_cols, tables, out)
    save_and_print(tables, out)

    if args.stage == "val":
        print("Validation numbers are optimistic: the cut-offs were tuned on this split.")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
