"""Download GSM8K and write data/splits/{train,val,test}.jsonl. Run once."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import config  # noqa: E402
from router.data import load_split, make_splits  # noqa: E402

if __name__ == "__main__":
    make_splits()
    for s in ("train", "val", "test"):
        rows = load_split(s)
        print(f"{s:5s} n={len(rows):5d}  unreadable gold answers={sum(r['gold'] is None for r in rows)}")
    print(f"written to {config.SPLIT_DIR}")
