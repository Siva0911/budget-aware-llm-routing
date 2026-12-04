"""Every setting that affects results. Change values here, not inside other modules.

Environment overrides:
  ROUTER_DATA_DIR / ROUTER_RESULTS_DIR   other data/results folders (e.g. synthetic tests)
  ROUTER_THINKING=1                      Qwen3 thinking mode (a different experimental condition)
  ROUTER_MAX_NEW_TOKENS                  generation length cap
  ROUTER_DTYPE=float16                   HF backend weights in float16 (T4 GPUs lack bfloat16)
  ROUTER_SMALL_MODEL / ROUTER_LARGE_MODEL other Qwen3 sizes (e.g. Qwen/Qwen3-0.6B, Qwen/Qwen3-14B)
  ROUTER_W_ACCURACY / ROUTER_W_COMPUTE / ROUTER_W_BUDGET   reward weights (see router/reward.py)
  ROUTER_TUNE_OBJECTIVE=reward           tune cut-offs for the weighted reward instead of accuracy
"""
import os
from pathlib import Path

# paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / os.environ.get("ROUTER_DATA_DIR", "data")
SPLIT_DIR = DATA_DIR / "splits"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / os.environ.get("ROUTER_RESULTS_DIR", "results")
# Optional batch-size-1 timing runs; when present, latency is re-estimated from them.
LATENCY_CACHE_DIR = ROOT / "data_latency" / "cache"

SEED = 42

# models
MODELS = {"small": os.environ.get("ROUTER_SMALL_MODEL", "Qwen/Qwen3-1.7B"),
          "large": os.environ.get("ROUTER_LARGE_MODEL", "Qwen/Qwen3-8B")}
# Parameter counts for the FLOPs proxy (2 * N * tokens). Other models: set ROUTER_<ROLE>_PARAMS.
KNOWN_PARAMS = {"Qwen/Qwen3-0.6B": 0.6e9, "Qwen/Qwen3-1.7B": 1.7e9, "Qwen/Qwen3-4B": 4.0e9,
                "Qwen/Qwen3-8B": 8.2e9, "Qwen/Qwen3-14B": 14.8e9, "Qwen/Qwen3-32B": 32.8e9}
MODEL_PARAMS = {role: float(os.environ.get(f"ROUTER_{role.upper()}_PARAMS", KNOWN_PARAMS.get(name, 0)))
                for role, name in MODELS.items()}
assert all(MODEL_PARAMS.values()), "unknown model size: set ROUTER_SMALL_PARAMS / ROUTER_LARGE_PARAMS"

ENABLE_THINKING = os.environ.get("ROUTER_THINKING", "0") == "1"
MAX_NEW_TOKENS = int(os.environ.get("ROUTER_MAX_NEW_TOKENS", 4096 if ENABLE_THINKING else 1024))
HF_DTYPE = os.environ.get("ROUTER_DTYPE", "auto")  # "auto" uses the model's bfloat16

PROMPT_TEMPLATE = (
    "Solve the following grade-school math problem. Reason step by step, "
    "then give the final answer as a single number inside \\boxed{{}}.\n\n"
    "Question: {question}"
)

# data
N_TRAIN = 1500  # from the official GSM8K train split
N_VAL = 500     # disjoint from train, also from GSM8K train
# Test = official 1,319 GSM8K test questions, used once after the design freeze.

# budget protocol
BLOCK_SIZE = 100
BUDGET_LEVELS = (0.1, 0.3, 0.5)
SCHEDULES = {  # per-block escalation limits, tiled over the stream; "random" draws per block
    "cycle_up": [0.1, 0.3, 0.5],
    "cycle_down": [0.5, 0.3, 0.1],
    "tight_then_loose": [0.1] * 4 + [0.3] * 4 + [0.5] * 5,
    "loose_then_tight": [0.5] * 4 + [0.3] * 4 + [0.1] * 5,
    "random": None,
}
N_TEST_ORDERINGS = 20
N_TUNE_ORDERINGS = 10

# policies
LINUCB_ALPHA = 1.0
LINUCB_RIDGE = 1.0
LINUCB_TRAIN_EPOCHS = 1
PACING_KAPPAS = (0.0, 0.05, 0.1, 0.2, 0.4)
# Fixed rule: keep the small answer when P(small correct) >= this, escalate otherwise (while
# budget is left). Not tuned. A round number for comparison: none of the four closest papers
# fixes it like this (see paper_baselines.py).
FIXED_CONFIDENCE = float(os.environ.get("ROUTER_FIXED_CONFIDENCE", 0.85))
CUTOFF_GRID_SIZE = 41
# Sampling consistency: answers saved per question, and the smaller counts tested from them.
N_SAMPLES = 5
SAMPLE_COUNTS = tuple(range(1, N_SAMPLES + 1))
# Temperature-perturbation signal: the original temperature and the slightly lower one compared
# with it (Dr. Sultan, Nov 19). See router/temperature.py.
TEMPERATURES = (1.0, 0.7)
# Two-stage router: share of questions (least confident first) that get sampled.
TWO_STAGE_SHARES = (0.25, 0.5, 0.75)
# The frozen setting (methodology draft, Nov 9): 2 samples on the 75% least confident questions,
# the cheapest validation setting a paired test couldn't separate from Yue's rule. The test run
# builds only this one, and H4 compares it with Yue's rule at 5 samples.
FINAL_K = 2
FINAL_SHARE = 0.75
# Ramirez et al.: questions used to start the percentile before the rule begins escalating.
PERCENTILE_WARMUP = 10

# reward (adviser, Oct 13)
# Three weighted metrics instead of many equal ones. Per question:
#   keep the small answer:  W_ACCURACY * small_correct
#   escalate:               W_ACCURACY * large_correct - W_COMPUTE * cost - W_BUDGET * pressure
#   sampled answers:        - W_COMPUTE * sample_cost, whichever way the question goes
# cost     = this question's large-model tokens / mean large-model tokens on train (about 1)
# pressure = how far the block is spending ahead of its allowance, 0..1 (see reward.py)
# Latency is reported but not rewarded: it barely varies between questions.
W_ACCURACY = float(os.environ.get("ROUTER_W_ACCURACY", 1.0))
W_COMPUTE = float(os.environ.get("ROUTER_W_COMPUTE", 0.1))
W_BUDGET = float(os.environ.get("ROUTER_W_BUDGET", 0.1))
# Accuracy by default: tuning for the reward left budget unused on Nov 2 (12.6% escalated at a
# 50% budget). The reward is still reported beside accuracy, and LinUCB still learns from it.
TUNE_OBJECTIVE = os.environ.get("ROUTER_TUNE_OBJECTIVE", "accuracy")  # or "reward"

# statistics and targets
N_BOOTSTRAP = 10_000
CI_LEVEL = 0.95
# The bar for beating the threshold router: 2 percentage points, as in the proposal. Used for H2
# (LinUCB vs threshold) and for the frozen router vs the free threshold router. Results also show
# the verdict at 0 (any real improvement). ROUTER_H2_MARGIN=0.002 gives a 0.2 pp bar.
H2_MARGIN = float(os.environ.get("ROUTER_H2_MARGIN", 0.02))
EFFICIENCY_TARGET = 0.85  # accuracy >= 85% and >= 85% of the large model's accuracy (proposal)
RETENTION_TARGET = 0.95   # stricter: >= 95% of the large model's accuracy (the 85% target was
                          # met by the small model alone on Oct 7)
