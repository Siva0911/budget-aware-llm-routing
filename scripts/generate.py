"""Run one model over one split and cache the outputs. Finished questions are skipped.

    python scripts/generate.py --role small --split val --limit 50
    python scripts/generate.py --role large --split val --limit 50 --load-4bit
    python scripts/generate.py --role large --split train --batch-size 8
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.generate import run_hf

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["small", "large"], required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only")
    ap.add_argument("--load-4bit", action="store_true", help="NF4 quantization, for small GPUs")
    ap.add_argument("--batch-size", type=int, default=1, help="1 gives measured latency")
    a = ap.parse_args()
    run_hf(a.role, a.split, a.limit, load_4bit=a.load_4bit, batch_size=a.batch_size)
