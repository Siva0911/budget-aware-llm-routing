"""Check cached outputs before building on them: accuracy, unreadable or cut-off answers,
how much room routing has, and how well each signal predicts a wrong small answer.

    python scripts/inspect_cache.py --split val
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
from router.features import _signals, available_families, family_columns, load_joined
from router.generate import cache_exists, read_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    split = ap.parse_args().split
    for role in ("small", "large"):
        if not cache_exists(role, split):
            print(f"{role}: no cache for {split} in {config.CACHE_DIR}")
            continue
        rows = read_cache(role, split)
        print(f"{role:5s} n={len(rows):5d} acc={np.mean([r['correct'] for r in rows]):.3f} "
              f"no_answer={sum(r['pred'] is None for r in rows)} "
              f"cut_off={sum(r['n_gen_tokens'] >= config.MAX_NEW_TOKENS for r in rows)} "
              f"mean_tokens={np.mean([r['n_gen_tokens'] for r in rows]):.0f} "
              f"mean_latency={np.mean([r['latency_s'] for r in rows]):.2f}s")
    if not cache_exists("small", split):
        sys.exit()
    if cache_exists("large", split):
        df = load_joined(split)
        S, L = df.small_correct, df.large_correct
        print(f"\njoined n={len(df)}")
        print(f"  escalation helps (small wrong, large right): {((S == 0) & (L == 1)).mean():.3f}")
        print(f"  escalation hurts (small right, large wrong): {((S == 1) & (L == 0)).mean():.3f}")
        print(f"  oracle ceiling (either right):               {((S == 1) | (L == 1)).mean():.3f}")
    else:  # small model only: signal strength can still be checked
        questions = {q["id"]: q["question"] for q in load_split(split)}
        rows = read_cache("small", split)
        df = pd.DataFrame([{**_signals(r, questions.get(r["id"], "")), "small_correct": int(r["correct"])}
                           for r in rows])
        S = df.small_correct
        print("\nno large-model cache yet, so routing headroom can't be computed")
    if S.nunique() == 2:
        print("\nAUROC for a wrong small answer (0.5 = no signal):")
        for c in family_columns([f for f in available_families(df) if not f.endswith("embedding")]):
            x = df[c].to_numpy(float)
            ok = np.isfinite(x)
            if ok.sum() > 20 and np.nanstd(x) > 0:
                a = roc_auc_score(1 - S[ok], x[ok])
                print(f"  {c:14s} {max(a, 1 - a):.3f}")
