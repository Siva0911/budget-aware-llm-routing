"""Temperature-perturbation signal for the small model (see router/temperature.py). Run after the
small model's cache exists. Finished questions are skipped.

    python scripts/temperature_signals.py --split val --batch-size 8
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.temperature import run_temperature

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()
    run_temperature(a.split, a.batch_size, a.limit, a.load_4bit)
