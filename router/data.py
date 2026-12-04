"""GSM8K splits, answer extraction and exact-match scoring."""
import json
import random
import re

from . import config

NUM_RE = r"-?\d[\d,]*(?:\.\d+)?"


def normalize_number(text):
    """'1,234.50', '$18', '18.' or '3/4' -> float; None if it isn't a number."""
    if text is None:
        return None
    s = text.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            return float(num) / float(den)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def gold_answer(answer_field):
    """GSM8K solutions end with '#### <number>'."""
    return normalize_number(answer_field.split("####")[-1])


def last_boxed(text):
    """Content of the last \\boxed{...}, allowing nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def extract_prediction(response):
    """Order of preference: \\boxed{}, '####', 'the answer is', last number."""
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.S)
    boxed = last_boxed(text)
    if boxed is not None:
        frac = re.search(r"\\d?frac\{(" + NUM_RE + r")\}\{(" + NUM_RE + r")\}", boxed)
        if frac:
            return normalize_number(f"{frac.group(1)}/{frac.group(2)}")
        nums = re.findall(NUM_RE, boxed)
        if nums:
            return normalize_number(nums[-1])
    for pattern in (r"####\s*\$?(" + NUM_RE + ")", r"answer is[:\s]*\$?(" + NUM_RE + ")"):
        hits = re.findall(pattern, text, flags=re.I)
        if hits:
            return normalize_number(hits[-1])
    nums = re.findall(NUM_RE, text)
    return normalize_number(nums[-1]) if nums else None


def is_correct(pred, gold):
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_splits(seed=config.SEED):
    """Train 1,500 and val 500 (disjoint) from GSM8K train; test = official 1,319."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    pool = list(ds["train"])
    idx = list(range(len(pool)))
    random.Random(seed).shuffle(idx)
    picks = {"train": idx[:config.N_TRAIN], "val": idx[config.N_TRAIN:config.N_TRAIN + config.N_VAL]}
    assert not set(picks["train"]) & set(picks["val"])
    for name, ids in picks.items():
        write_jsonl(config.SPLIT_DIR / f"{name}.jsonl",
                    [{"id": f"gsm8k-train-{i}", "question": pool[i]["question"],
                      "gold": gold_answer(pool[i]["answer"])} for i in sorted(ids)])
    write_jsonl(config.SPLIT_DIR / "test.jsonl",
                [{"id": f"gsm8k-test-{i}", "question": r["question"], "gold": gold_answer(r["answer"])}
                 for i, r in enumerate(ds["test"])])


def load_split(name):
    return read_jsonl(config.SPLIT_DIR / f"{name}.jsonl")
