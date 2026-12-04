"""Baselines that copy how the four closest papers decide when to escalate (Dr. Sultan, Oct 28:
"which papers do you follow, and how do they set the threshold?").

Each rule keeps the paper's own signal and its own way of setting the threshold, then runs
under the same block budgets as every other router:

  jitkrittum2023_confidence   Jitkrittum et al., NeurIPS 2023. Confidence-based deferral (Chow's
                              rule): escalate when the small model's confidence is low. Signal:
                              mean token log-probability. Threshold: set so the share escalated
                              matches the budget (a point on their deferral curve).
  gupta2024_quantiles         Gupta et al., ICLR 2024. Post-hoc deferral rule: a logistic model on
                              quantiles of the token log-probabilities (plus response length),
                              trained on train. Threshold: set to match the budget's deferral rate.
  ramirez2024_margin          Ramirez et al., COLM 2024. Escalate when the margin between the top
                              two tokens at the first token is small. Signal: first-token margin.
                              Threshold: a percentile tied to the budget, started on the first
                              PERCENTILE_WARMUP questions and updated on every question seen.
  yue2024_consistency         Yue et al., ICLR 2024. Sample several answers and keep the small
                              answer when enough of them agree on one answer. Signal: share of
                              samples on the majority answer (vote_k5), and the kept answer is that
                              majority answer. Threshold: the agreement level is tuned on held-out
                              data (validation). Two differences stay: chain-of-thought prompts
                              only, and 5 samples where they use 20.
  ramirez_mean_margin         The earlier version of the Ramirez rule (mean margin over all tokens,
                              budget-rate threshold). Kept because the first token says little on
                              step-by-step answers, and the comparison shouldn't be flattered.

"rate" thresholds use no labels: the cut-off is the score quantile that escalates exactly the
budget share of validation questions. "tuned" thresholds pick the best cut-off on validation,
like our own threshold router. "rolling" thresholds use no labels and no validation data.
None of the four uses a fixed 80-85% confidence threshold.
"""
import bisect

import numpy as np

from . import config
from .policies import Router, ThresholdRouter

# name -> (columns, how the score is built, threshold method)
PAPER_RULES = {
    "jitkrittum2023_confidence": {"cols": ["mean_logprob"], "score": "low_is_risky", "threshold": "rate"},
    "gupta2024_quantiles": {"cols": ["lp_min", "lp_q10", "lp_q25", "lp_q50", "resp_len"],
                            "score": "logistic", "threshold": "rate"},
    "ramirez2024_margin": {"cols": ["margin_first"], "score": "low_is_risky", "threshold": "rolling"},
    "ramirez_mean_margin": {"cols": ["margin_mean"], "score": "low_is_risky", "threshold": "rate"},
    "yue2024_consistency": {"cols": ["vote_k5"], "score": "low_is_risky", "threshold": "tuned",
                            "kept": "vote_correct_k5"},
}


class SignalRouter(Router):
    """Score = minus one signal, so a low value (low confidence, small margin, little
    agreement) means more worth escalating."""

    def __init__(self, feature_idx, name):
        super().__init__(feature_idx)
        self.name = name

    def static_scores(self, X):
        return -self._x(np.atleast_2d(X))[:, 0]


class RollingPercentileRouter(SignalRouter):
    """Escalate when the score is above the budget's percentile of every score seen so far in
    this stream. Keeps the small answer during the warm-up."""

    def __init__(self, feature_idx, name):
        super().__init__(feature_idx, name)
        self.seen = []

    def reset(self):
        self.seen = []

    def static_scores(self, X):
        return None  # the cut-off moves with every question

    def score(self, x, st):
        return -float(self._x(x)[0])

    def decide(self, x, st, s=None):
        s = self.score(x, st) if s is None else s
        bisect.insort(self.seen, s)
        if len(self.seen) <= config.PERCENTILE_WARMUP:
            return False
        return s > self.seen[int((1.0 - st.rate) * (len(self.seen) - 1))]


def calibrate_to_rate(router, X_val):
    """Cut-off per budget level that escalates that share of validation questions."""
    s = router.static_scores(X_val)
    router.kappa = 0.0
    router.cutoffs = {r: float(np.quantile(s, 1.0 - r)) for r in config.BUDGET_LEVELS}
    return router.cutoffs


def available_rules(columns):
    return {k: v for k, v in PAPER_RULES.items() if set(v["cols"]) <= set(columns)}


def build(name, idx, X_train, small_correct_train):
    rule = PAPER_RULES[name]
    if rule["score"] == "logistic":
        r = ThresholdRouter(idx).fit(X_train, small_correct_train)
        r.name = name
    elif rule["threshold"] == "rolling":
        r = RollingPercentileRouter(idx, name)
    else:
        r = SignalRouter(idx, name)
    r.kept_col = rule.get("kept", r.kept_col)
    return r
