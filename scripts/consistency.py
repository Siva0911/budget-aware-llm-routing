"""Sampling-consistency signal for the small model: k sampled answers per question, compared
with the greedy answer. Run after the small model's cache exists. Finished questions are skipped,
so it can be added to the Oct 7 run without redoing anything else.

    python scripts/consistency.py --split val --samples 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.consistency import run_consistency

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8, help="questions per generate call")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run_consistency(a.split, a.samples, a.batch_size, a.max_tokens, a.limit)
