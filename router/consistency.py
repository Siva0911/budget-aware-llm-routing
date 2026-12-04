"""Sampling consistency for the small model (Yue et al., 2024; Wang et al., 2023).

The small model answers each question k more times with sampling. If it is confidently wrong
on the greedy answer, the samples often disagree with it, which the single-answer signals
(log-prob, entropy, P(True)) can't see. The Oct 22 analysis found that the errors the router
misses look exactly like correct answers on those signals, so this is the signal to test next.

  agree_rate   share of the k samples whose answer equals the greedy answer
  n_distinct   number of different answers among the k samples
  vote_rate    share of the k samples on the most common answer (Yue et al.'s agreement)

Questions are batched (batch_size questions x k samples per generate call). Resumable: finished
questions are skipped. Output: data/cache/small_{split}_consistency.jsonl
"""
import json
from collections import Counter

import numpy as np

from . import config
from .data import extract_prediction, is_correct, load_split, read_jsonl
from .generate import build_prompt, load_model, read_cache

# Qwen3's recommended sampling settings for non-thinking mode.
TEMPERATURE, TOP_P, TOP_K = 0.7, 0.8, 20


def consistency_path(split):
    return config.CACHE_DIR / f"small_{split}_consistency.jsonl"


def summarize(greedy_pred, sample_preds):
    preds = list(sample_preds)
    agree = float(np.mean([is_correct(p, greedy_pred) for p in preds])) if preds else 0.0
    votes = Counter(round(p, 6) for p in preds if p is not None)
    answer, count = votes.most_common(1)[0] if votes else (None, 0)
    return {"agree_rate": agree, "n_distinct": len(votes) or len(preds),
            "vote_rate": count / max(len(preds), 1), "vote_answer": answer}


def sample_signals(greedy_pred, sample_preds, gold):
    """The signals again for the first k samples, for each k in config.SAMPLE_COUNTS, plus
    whether the majority answer is right (a router may keep that answer instead of the greedy
    one). Fewer samples can be tested from the saved answers, with no GPU."""
    out = {}
    for k in config.SAMPLE_COUNTS:
        if len(sample_preds) >= k:
            s = summarize(greedy_pred, sample_preds[:k])
            out.update({f"agree_k{k}": s["agree_rate"], f"distinct_k{k}": s["n_distinct"],
                        f"vote_k{k}": s["vote_rate"],
                        f"vote_correct_k{k}": int(is_correct(s["vote_answer"], gold))})
    return out


def run_consistency(split, samples=5, batch_size=8, max_tokens=768, limit=None):
    import torch

    cached = {r["id"]: r for r in read_cache("small", split)}
    questions = [q for q in load_split(split) if q["id"] in cached][:limit or None]
    path = consistency_path(split)
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"[consistency/{split}] already computed")
        return

    tok, model = load_model("small")
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}

    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        enc = tok([build_prompt(tok, q["question"]) for q in batch], return_tensors="pt",
                  padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                                 top_k=TOP_K, max_new_tokens=max_tokens, num_return_sequences=samples,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen = out[:, enc["input_ids"].shape[1]:].cpu()
        rows = []
        for b, q in enumerate(batch):
            preds, n_tokens = [], 0
            for s in range(samples):
                ids = gen[b * samples + s].tolist()
                cut = next((i for i, t in enumerate(ids) if t in stop_ids), len(ids))
                n_tokens += cut
                preds.append(extract_prediction(tok.decode(ids[:cut], skip_special_tokens=True)))
            rows.append({"id": q["id"], **summarize(cached[q["id"]]["pred"], preds),
                         "sample_preds": preds, "consistency_gen_tokens": n_tokens})
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"[consistency/{split}] {start + len(batch)}/{len(todo)}")
