"""Run one frozen Qwen3 model over a split and cache what routing needs.

One JSONL row per question:
  id, gold, response, pred, correct, n_prompt_tokens, n_gen_tokens,
  token_logprobs, token_entropies, token_margins (top-1 minus top-2 probability),
  token_strs (text of each token, used to find the answer), latency_s, latency_kind

With batch_size=1, latency_s is measured per question. With bigger batches it is the batch
time shared equally ("amortized"). Use the same precision for every split.
torch is imported inside the functions, so the analysis runs without it.
"""
import json
import time

from . import config
from .data import extract_prediction, is_correct, load_split, read_jsonl


def cache_path(role, split):
    return config.CACHE_DIR / f"{role}_{split}.jsonl"


def cache_exists(role, split):
    return cache_path(role, split).exists()


def read_cache(role, split):
    return read_jsonl(cache_path(role, split)) if cache_exists(role, split) else []


def load_model(role, load_4bit=False):
    """Tokenizer and model for a role. Left padding, so batched generation works."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(config.SEED)
    tok = AutoTokenizer.from_pretrained(config.MODELS[role], padding_side="left")
    dtype = config.HF_DTYPE if config.HF_DTYPE == "auto" else getattr(torch, config.HF_DTYPE)
    kwargs = {"torch_dtype": dtype, "device_map": "auto"}
    if load_4bit:
        # Layers that don't fit on a small GPU (6 GB laptop) are kept on the CPU in fp32.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True)
        if torch.cuda.is_available():
            gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            kwargs["max_memory"] = {0: f"{max(gpu_gib - 1.5, 1.0):.1f}GiB", "cpu": "24GiB"}
    return tok, AutoModelForCausalLM.from_pretrained(config.MODELS[role], **kwargs).eval()


def build_prompt(tokenizer, question):
    messages = [{"role": "user", "content": config.PROMPT_TEMPLATE.format(question=question)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=config.ENABLE_THINKING)


def _row(q, response, n_prompt, lps, ents, margins, strs, latency, kind):
    pred = extract_prediction(response)
    return {
        "id": q["id"], "gold": q["gold"], "response": response, "pred": pred,
        "correct": bool(is_correct(pred, q["gold"])),
        "n_prompt_tokens": n_prompt, "n_gen_tokens": len(lps),
        "token_logprobs": [round(x, 5) for x in lps],
        "token_entropies": [round(x, 5) for x in ents],
        "token_margins": [round(x, 5) for x in margins],
        "token_strs": list(strs),
        "latency_s": latency, "latency_kind": kind,
    }


def _append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pending(role, split, limit=None):
    """Questions still to answer."""
    questions = load_split(split)[:limit] if limit else load_split(split)
    done = {r["id"] for r in read_cache(role, split)}
    return [q for q in questions if q["id"] not in done]


def run_hf(role, split, limit=None, load_4bit=False, batch_size=1):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    todo = _pending(role, split, limit)
    if not todo:
        print(f"[{role}/{split}] already cached")
        return
    tok, model = load_model(role, load_4bit)
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    cuda = torch.cuda.is_available()

    class StepStats(LogitsProcessor):
        """Records log-prob, entropy and top-2 margin of the greedy choice at each step, so the
        full score tables (151,936 values per question per step) never pile up in GPU memory."""

        def __init__(self):
            self.lp, self.ent, self.mar = [], [], []

        def __call__(self, input_ids, scores):
            logp = torch.log_softmax(scores.float(), dim=-1)
            top2 = logp.topk(2, dim=-1).values  # greedy picks the top token
            self.lp.append(top2[:, 0])
            self.ent.append(-(logp.exp() * logp).nan_to_num().sum(-1))
            self.mar.append(top2[:, 0].exp() - top2[:, 1].exp())
            return scores

    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        enc = tok([build_prompt(tok, q["question"]) for q in batch], return_tensors="pt",
                  padding=True).to(model.device)
        stats = StepStats()
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            seqs = model.generate(**enc, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  logits_processor=LogitsProcessorList([stats]),
                                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        gen = seqs[:, enc["input_ids"].shape[1]:].cpu()
        lp_all = torch.stack(stats.lp, 1).cpu()
        ent_all = torch.stack(stats.ent, 1).cpu()
        mar_all = torch.stack(stats.mar, 1).cpu()
        measured = batch_size == 1
        rows = []
        for b, q in enumerate(batch):
            ids = gen[b].tolist()
            stop = next((t for t, i in enumerate(ids) if i in stop_ids), None)
            n = len(ids) if stop is None else stop + 1  # the stop token keeps its stats
            answer = ids if stop is None else ids[:stop]
            rows.append(_row(q, tok.decode(answer, skip_special_tokens=True),
                             int(enc["attention_mask"][b].sum()),
                             lp_all[b, :n].tolist(), ent_all[b, :n].tolist(), mar_all[b, :n].tolist(),
                             tok.batch_decode([[i] for i in ids[:n]]),
                             wall if measured else wall / len(batch),
                             "measured" if measured else "amortized"))
        _append(cache_path(role, split), rows)
        print(f"[{role}/{split}] {start + len(batch)}/{len(todo)} ({wall:.1f}s)")
