"""Add P(True) and hidden-state embeddings for the small model. Run after the small model's
cache exists. Finished questions are skipped. (Sampling consistency: scripts/consistency.py.)

    python scripts/extra_signals.py --split val --limit 50
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.signals import run_signals

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()
    run_signals(a.split, a.limit, a.load_4bit)
