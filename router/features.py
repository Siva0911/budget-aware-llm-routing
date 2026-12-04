"""Join the small/large caches into one table per split, and define the signal library.

Every signal comes from the small model only, so a real router has it when deciding.
The correct answer is never an input; small_correct / large_correct are labels for
training and scoring.

FAMILIES group the signals by the earlier work that uses them; PRIOR_SETS are the
signal sets of individual earlier approaches (the "paper X" baselines).
"""
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config
from .consistency import consistency_path, sample_signals
from .data import NUM_RE, last_boxed, load_split, read_jsonl
from .generate import read_cache
from .reward import escalation_cost, sample_cost
from .signals import emb_path, signals_path
from .temperature import temperature_path

PROPOSAL_SIGNALS = ["q_len", "resp_len", "mean_logprob", "mean_entropy"]  # the original proposal
N_PCS = 16

FAMILIES = {
    "length":             ["q_len", "resp_len"],
    "seq_prob":           ["mean_logprob", "sum_logprob"],
    "token_quantiles":    ["lp_min", "lp_q10", "lp_q25", "lp_q50"],
    "entropy":            ["mean_entropy", "ent_max", "ent_q90"],
    "margin":             ["margin_mean", "margin_min", "margin_q10"],
    "answer_tokens":      ["ans_logprob", "ans_margin", "ans_found", "tail_logprob"],
    "structure":          ["n_steps", "q_numbers", "resp_numbers"],
    "self_verification":  ["p_true"],
    "consistency":        ["agree_rate", "n_distinct"],
    "temperature":        ["temp_kl_mean", "temp_kl_max", "temp_logratio_mean"],
    "query_embedding":    [f"qpc_{i}" for i in range(N_PCS)],
    "response_embedding": [f"rpc_{i}" for i in range(N_PCS)],
}
# family -> (source, extra cost beyond the single greedy answer)
FAMILY_INFO = {
    "length":             ("Gupta et al. 2024 (length control)", "free"),
    "seq_prob":           ("Kadavath et al. 2022; Gupta et al. 2024", "free"),
    "token_quantiles":    ("Gupta et al. 2024", "free"),
    "entropy":            ("Malinin & Gales 2021", "free"),
    "margin":             ("Ramirez et al. 2024", "free"),
    "answer_tokens":      ("this project: confidence on the boxed answer", "free"),
    "structure":          ("this project: reasoning-step counts", "free"),
    "self_verification":  ("Kadavath et al. 2022; Aggarwal et al. 2024", "1 prefill pass"),
    "consistency":        ("Yue et al. 2024", "k generations"),
    # Free in a deployed router: the same numbers come from the logits while the answer is written.
    "temperature":        ("Dr. Sultan's suggestion: temperature perturbation", "free"),
    "query_embedding":    ("Ong et al. 2025; Ding et al. 2024", "1 prefill pass"),
    "response_embedding": ("Azaria & Mitchell 2023", "1 prefill pass"),
}
PRIOR_SETS = {
    "proposal_v1":           PROPOSAL_SIGNALS,
    "max_confidence":        ["mean_logprob"],
    "margin_ramirez":        FAMILIES["margin"],
    "quantiles_gupta":       FAMILIES["token_quantiles"] + ["resp_len"],
    "entropy_malinin":       FAMILIES["entropy"],
    "p_true_kadavath":       FAMILIES["self_verification"],
    "consistency_yue":       FAMILIES["consistency"],
    "query_router_routellm": FAMILIES["query_embedding"],
    "internal_state_azaria": FAMILIES["response_embedding"],
}


def answer_span(strs):
    """Indices of the tokens that spell the content of the last \\boxed{...}."""
    if not strs:
        return None
    text = "".join(strs)
    start, content = text.rfind("\\boxed{"), last_boxed(text)
    if start < 0 or content is None:
        return None
    lo = start + len("\\boxed{")
    hi = max(lo + len(content), lo + 1)
    ends = np.cumsum([len(s) for s in strs])
    starts = ends - np.array([len(s) for s in strs])
    idx = np.flatnonzero((ends > lo) & (starts < hi))
    return idx if len(idx) else None


def _signals(row, question):
    lps = np.asarray(row["token_logprobs"], dtype=float)
    ents = np.asarray(row["token_entropies"], dtype=float)
    mar = np.asarray(row["token_margins"], dtype=float)
    span = answer_span(row["token_strs"])
    resp = row["response"]
    return {
        "q_len": float(np.log1p(row["n_prompt_tokens"])),
        "resp_len": float(np.log1p(row["n_gen_tokens"])),
        "mean_logprob": float(lps.mean()),
        "sum_logprob": float(lps.sum()),
        "lp_min": float(lps.min()),
        "lp_q10": float(np.quantile(lps, 0.10)),
        "lp_q25": float(np.quantile(lps, 0.25)),
        "lp_q50": float(np.quantile(lps, 0.50)),
        "mean_entropy": float(ents.mean()),
        "ent_max": float(ents.max()),
        "ent_q90": float(np.quantile(ents, 0.90)),
        "margin_mean": float(mar.mean()),
        "margin_min": float(mar.min()),
        "margin_q10": float(np.quantile(mar, 0.10)),
        "margin_first": float(mar[0]),
        "tail_logprob": float(lps[-16:].mean()),
        "ans_found": float(span is not None),
        "ans_logprob": np.nan if span is None else float(lps[span].mean()),
        "ans_margin": np.nan if span is None else float(mar[span].mean()),
        "n_steps": float(sum("=" in line for line in resp.splitlines())),
        "q_numbers": float(len(re.findall(NUM_RE, question))),
        "resp_numbers": float(np.log1p(len(re.findall(NUM_RE, resp)))),
    }


def latency_model(role):
    """latency = a + b * generated tokens, fitted on measured batch-size-1 runs if present."""
    path = config.LATENCY_CACHE_DIR / f"{role}_test.jsonl"
    if not path.exists():
        return None
    rows = [r for r in read_jsonl(path) if r.get("latency_kind") == "measured"]
    if len(rows) < 20:
        return None
    b, a = np.polyfit([r["n_gen_tokens"] for r in rows], [r["latency_s"] for r in rows], 1)
    return a, b


def read_by_id(path):
    """The rows of a JSONL file as {id: row}, or {} if the file isn't there yet."""
    return {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}


def load_joined(split):
    """One row per question: small-model signals, both models' correctness, and costs."""
    small = {r["id"]: r for r in read_cache("small", split)}
    large = {r["id"]: r for r in read_cache("large", split)}
    for role, cache in (("small", small), ("large", large)):
        fit = latency_model(role)
        if fit is not None:
            for r in cache.values():
                r["latency_s"] = fit[0] + fit[1] * r["n_gen_tokens"]
    questions = {q["id"]: q["question"] for q in load_split(split)}
    extra, sampled = read_by_id(signals_path(split)), read_by_id(consistency_path(split))
    cooled = read_by_id(temperature_path(split))
    only_one = set(small) ^ set(large)
    if only_one:
        print(f"[{split}] warning: {len(only_one)} questions cached for one model only; dropped")
    rows = []
    for i in sorted(set(small) & set(large)):
        s, l, e, k, t = small[i], large[i], extra.get(i, {}), sampled.get(i, {}), cooled.get(i, {})
        preds = k.get("sample_preds", [])
        gen_tokens = k.get("consistency_gen_tokens", 0)
        rows.append({
            "id": i, **_signals(s, questions.get(i, "")),
            **sample_signals(s["pred"], preds, s["gold"]),
            "p_true": e.get("p_true", np.nan),
            "agree_rate": k.get("agree_rate", np.nan),
            "n_distinct": k.get("n_distinct", np.nan),
            **{c: t.get(c, np.nan) for c in FAMILIES["temperature"]},
            "extra_prefill_tokens": e.get("extra_prefill_tokens", 0),
            "extra_gen_tokens": gen_tokens,
            # one sampled answer, counted like the other tokens: its prompt plus what it generates
            "sample_tokens": s["n_prompt_tokens"] + gen_tokens / max(len(preds), 1),
            "small_correct": int(s["correct"]), "large_correct": int(l["correct"]),
            "small_latency": s["latency_s"], "large_latency": l["latency_s"],
            "small_tokens": s["n_prompt_tokens"] + s["n_gen_tokens"],
            "large_tokens": l["n_prompt_tokens"] + l["n_gen_tokens"],
        })
    return pd.DataFrame(rows)


def load_frames(stage, embeddings=True):
    """Train, val and (only when asked for) test, with costs and embedding columns added."""
    frames = {"train": load_joined("train"), "val": load_joined("val")}
    if stage == "test":
        frames["test"] = load_joined("test")
    if embeddings:
        add_embedding_pcs(frames)
    add_escalation_cost(frames)
    return frames


def add_escalation_cost(frames):
    """esc_cost = large-model tokens / mean large-model tokens on TRAIN (used by the reward).
    sample_cost = the same for one sampled small-model answer."""
    mean_train = frames["train"]["large_tokens"].mean()
    for df in frames.values():
        df["esc_cost"] = escalation_cost(df["large_tokens"], mean_train)
        df["sample_cost"] = sample_cost(df["sample_tokens"], mean_train)


def add_embedding_pcs(frames, n=N_PCS):
    """Add qpc_*/rpc_* columns: hidden states projected on PCA components fitted on TRAIN."""
    loaded = {s: dict(np.load(emb_path(s), allow_pickle=True)) for s in frames if emb_path(s).exists()}
    if "train" not in loaded:
        return
    for key, prefix in (("q_emb", "qpc"), ("r_emb_mid", "rpc")):
        pca = PCA(n_components=min(n, loaded["train"][key].shape[1]), random_state=config.SEED)
        pca.fit(loaded["train"][key].astype(np.float32))
        for split, df in frames.items():
            if split not in loaded:
                continue
            pos = {i: j for j, i in enumerate(loaded[split]["ids"])}
            proj = pca.transform(loaded[split][key].astype(np.float32))
            for c in range(proj.shape[1]):
                df[f"{prefix}_{c}"] = [proj[pos[i], c] if i in pos else np.nan for i in df["id"]]


def available_families(df):
    """Families whose signals were computed for (almost) every question."""
    return [f for f, cols in FAMILIES.items()
            if all(c in df.columns for c in cols) and df[cols].notna().mean().mean() > 0.9]


def samples_needed(cols):
    """Sampled answers per question a set of signals needs (0 for the free ones)."""
    counts = [config.N_SAMPLES for c in cols if c in FAMILIES["consistency"]]
    counts += [int(c.rsplit("_k", 1)[1]) for c in cols if re.fullmatch(r".+_k\d+", c)]  # agree_k3 -> 3
    return max(counts, default=0)


def family_columns(families):
    return [c for f in families for c in FAMILIES[f]]


class Standardizer:
    """z-scores fitted on the training split only; missing values become the training mean."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, df):
        x = df[self.columns].to_numpy(float)
        self.mean, self.std = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-8
        return self

    def transform(self, df):
        return np.nan_to_num((df[self.columns].to_numpy(float) - self.mean) / self.std)
