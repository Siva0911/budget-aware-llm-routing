"""Temperature-perturbation signal for the small model (Dr. Sultan's suggestion, Nov 19).

The small model reads its own saved answer once more. At every answer token we compare the
model's word probabilities at the original temperature (1.0) with a slightly lower one (0.7):

  temp_kl_mean        mean KL divergence between the two distributions over the answer
  temp_kl_max         the largest KL divergence at any one token
  temp_logratio_mean  mean change in the answer tokens' log-probability, low minus original

When the model is sure, cooling barely changes its probabilities; when it is unsure, they move.
Nothing is generated: one forward pass per question over the saved answer, so the answers stay
exactly as they are. In a deployed router this costs nothing, because the same numbers can be
taken from the logits while the answer is written; the extra pass here only exists because the
answers were already saved.

Output (resumable): data/cache/small_{split}_temperature.jsonl
"""
import json

from . import config
from .data import load_split, read_jsonl
from .generate import build_prompt, load_model, read_cache


def temperature_path(split):
    return config.CACHE_DIR / f"small_{split}_temperature.jsonl"


def temperature_stats(logits, targets, high=config.TEMPERATURES[0], low=config.TEMPERATURES[1]):
    """logits: (n_tokens, vocab) for the answer positions; targets: the answer's token ids."""
    import torch

    lp_high = torch.log_softmax(logits.float() / high, dim=-1)
    lp_low = torch.log_softmax(logits.float() / low, dim=-1)
    kl = (lp_high.exp() * (lp_high - lp_low)).sum(-1)
    picked = targets.unsqueeze(-1)
    ratio = (lp_low.gather(-1, picked) - lp_high.gather(-1, picked)).squeeze(-1)
    return {"temp_kl_mean": float(kl.mean()), "temp_kl_max": float(kl.max()),
            "temp_logratio_mean": float(ratio.mean())}


def run_temperature(split, batch_size=8, limit=None, load_4bit=False):
    import torch

    cached = {r["id"]: r for r in read_cache("small", split)}
    questions = [q for q in load_split(split) if q["id"] in cached][:limit or None]
    path = temperature_path(split)
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        print(f"[temperature/{split}] already computed")
        return

    tok, model = load_model("small", load_4bit)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        prompts = [tok(build_prompt(tok, q["question"]))["input_ids"] for q in batch]
        answers = [tok(cached[q["id"]]["response"], add_special_tokens=False)["input_ids"] or [pad]
                   for q in batch]
        # Right padding: padding after the text never changes the text's own logits.
        seqs = [p + a for p, a in zip(prompts, answers)]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        rows = []
        for b, q in enumerate(batch):
            p, n = len(prompts[b]), len(answers[b])
            # The logits at position t predict token t + 1.
            stats = temperature_stats(logits[b, p - 1:p + n - 1], ids[b, p:p + n])
            rows.append({"id": q["id"], **stats, "n_answer_tokens": n})
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"[temperature/{split}] {start + len(batch)}/{len(todo)}")
