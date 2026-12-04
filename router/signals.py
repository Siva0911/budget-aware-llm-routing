"""Extra small-model signals that need more than the single greedy answer.

Run after the small model's cache exists. Uses the HF backend on the same small model.
  p_true      P("Yes") when the small model is asked whether its own answer is correct
              (Kadavath et al., 2022; AutoMix). Cost: one extra prefill pass.
  q_emb       last-layer hidden state at the last prompt token (query representation,
              as in query-only routers). Same pass as below.
  r_emb_mid   middle-layer hidden state at the last answer token (Azaria & Mitchell, 2023).
Sampling consistency (agree_rate, n_distinct) moved to router/consistency.py, with its own
cache file, so it can be added to a finished run.

Outputs (resumable): data/cache/small_{split}_signals.jsonl and small_{split}_emb.npz
"""
import json

import numpy as np

from . import config
from .data import load_split, read_jsonl
from .generate import build_prompt, load_model, read_cache

VERIFY_TEMPLATE = ("Question: {question}\n\nProposed solution:\n{response}\n\n"
                   "Is the final answer of the proposed solution correct? Reply with only Yes or No.")


def signals_path(split):
    return config.CACHE_DIR / f"small_{split}_signals.jsonl"


def emb_path(split):
    return config.CACHE_DIR / f"small_{split}_emb.npz"


def run_signals(split, limit=None, load_4bit=False):
    import torch

    cached = {r["id"]: r for r in read_cache("small", split)}
    questions = [q for q in load_split(split) if q["id"] in cached][:limit or None]
    done = {r["id"] for r in read_jsonl(signals_path(split))} if signals_path(split).exists() else set()
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"[signals/{split}] already computed")
        return

    tok, model = load_model("small", load_4bit)
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    mid = model.config.num_hidden_layers // 2

    emb = {"ids": [], "q_emb": [], "r_emb_mid": []}
    if emb_path(split).exists():
        old = np.load(emb_path(split), allow_pickle=True)
        emb = {k: list(old[k]) for k in emb}

    rows = []
    for n, q in enumerate(todo, 1):
        c = cached[q["id"]]
        prompt = build_prompt(tok, q["question"])
        with torch.no_grad():
            p_ids = tok(prompt, return_tensors="pt")["input_ids"]
            r_ids = tok(c["response"], add_special_tokens=False, return_tensors="pt")["input_ids"]
            hs = model(torch.cat([p_ids, r_ids], 1).to(model.device), output_hidden_states=True).hidden_states
            emb["ids"].append(q["id"])
            emb["q_emb"].append(hs[-1][0, p_ids.shape[1] - 1].float().cpu().numpy().astype(np.float16))
            emb["r_emb_mid"].append(hs[mid][0, -1].float().cpu().numpy().astype(np.float16))

            v_prompt = tok.apply_chat_template(
                [{"role": "user", "content": VERIFY_TEMPLATE.format(question=q["question"],
                                                                    response=c["response"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            v_ids = tok(v_prompt, return_tensors="pt")["input_ids"].to(model.device)
            two = torch.softmax(model(v_ids).logits[0, -1].float()[[yes_id, no_id]], dim=-1)
            row = {"id": q["id"], "p_true": float(two[0]),
                   "extra_prefill_tokens": int(v_ids.shape[1] + p_ids.shape[1] + r_ids.shape[1]),
                   "extra_gen_tokens": 0}
        rows.append(row)
        if n % 25 == 0 or n == len(todo):
            with open(signals_path(split), "a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            np.savez_compressed(emb_path(split), ids=np.array(emb["ids"]),
                                **{k: np.stack(v) for k, v in emb.items() if k != "ids"})
            rows = []
            print(f"[signals/{split}] {n}/{len(todo)}")
