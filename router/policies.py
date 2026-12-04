"""Routers. Every router turns (signals x, budget state) into a score, where higher means
more worth escalating, and escalates when

    score > c[rate] + kappa * log((rate + eps) / (pace + eps))

c[rate] is tuned per budget level on validation. kappa is the pacing strength: with
kappa = 0 the cut-off is a fixed threshold per budget level; with kappa > 0 it rises when
the block's allowance is being used up too fast and falls when budget is left over.
The simulator enforces the hard limit for every router.

  AlwaysSmall                 never escalates
  FirstCome                   escalates each block's first questions, up to the limit
  RandomRouter                escalates at the current pace
  ThresholdRouter             logistic P(small correct | x); score = 1 - P   (baseline)
  LinUCBRouter                two-arm LinUCB (accept / escalate) learning from partial
                              feedback; score = UCB(escalate) - UCB(accept)   (proposal)
  TwoStageRouter              cheap signals first; sampled answers only on the unsure questions
  oracle_escalations()        hindsight optimum under the same budget
Learned non-linear scorers live in scorers.py.
"""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config
from .budget import allowance, blocks

EPS = 1e-3


class Router:
    name = "router"

    def __init__(self, feature_idx=None):
        self.feature_idx = None if feature_idx is None else list(feature_idx)
        self.cutoffs = {}
        self.kappa = 0.0
        self.k = 0  # sampled answers this router reads per question
        self.kept_col = "small_correct"  # the answer it keeps when it doesn't escalate

    def _x(self, x):
        return x if self.feature_idx is None else x[..., self.feature_idx]

    def static_scores(self, X):
        """All scores at once, when they don't depend on the budget state. Otherwise None."""
        return None

    def score(self, x, st):
        return float(self.static_scores(x)[0])

    def cutoff(self, st):
        c = self.cutoffs.get(st.rate, 0.0)
        if self.kappa:
            c += self.kappa * math.log((st.rate + EPS) / (st.pace + EPS))
        return c

    def decide(self, x, st, s=None):
        return (self.score(x, st) if s is None else s) > self.cutoff(st)

    def update(self, x, st, escalated, reward):
        pass

    def reset(self):
        """Called before each stream, for routers that remember what they have seen."""

    def samples_used(self, X):
        return np.full(len(X), self.k)


class AlwaysSmall(Router):
    name = "always_small"

    def static_scores(self, X):
        return np.full(len(np.atleast_2d(X)), -np.inf)


class FirstCome(Router):
    name = "first_come"

    def static_scores(self, X):
        return np.full(len(np.atleast_2d(X)), np.inf)


class RandomRouter(Router):
    name = "random"

    def __init__(self, seed=config.SEED):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def decide(self, x, st, s=None):
        return bool(self.rng.random() < st.pace)


class ThresholdRouter(Router):
    """Baseline: logistic confidence estimate + one threshold per budget level."""
    name = "threshold"

    def fit(self, X, small_correct):
        self.model = LogisticRegression(C=1.0, max_iter=2000).fit(self._x(X), small_correct)
        return self

    def static_scores(self, X):
        return 1.0 - self.model.predict_proba(self._x(np.atleast_2d(X)))[:, 1]


class TwoStageRouter(Router):
    """Sampling costs as much as the large model, so pay for it only where it can change the
    decision. Two fitted ThresholdRouters: `cheap` reads the free signals, `full` also reads k
    sampled answers. Questions with P(small correct) >= sure_above on the cheap signals skip
    sampling and keep the cheap score; the rest use the full score. Set kept_col to say which
    answer each question keeps (see scripts/run_cost_study.py)."""
    name = "two_stage"

    def __init__(self, cheap, full, sure_above, k):
        super().__init__()
        self.cheap, self.full, self.sure_above, self.k = cheap, full, sure_above, k

    def unsure(self, X):
        return 1.0 - self.cheap.static_scores(X) < self.sure_above

    def samples_used(self, X):
        return self.k * self.unsure(X)

    def static_scores(self, X):
        return np.where(self.unsure(X), self.full.static_scores(X), self.cheap.static_scores(X))


class LinUCBRouter(Router):
    """Disjoint LinUCB with arm 0 = accept the small answer, arm 1 = escalate."""
    name = "linucb"

    def __init__(self, dim, feature_idx=None, alpha=config.LINUCB_ALPHA, ridge=config.LINUCB_RIDGE,
                 budget_in_context=False):
        super().__init__(feature_idx)
        self.alpha, self.budget_in_context = alpha, budget_in_context
        d = 1 + dim + (3 if budget_in_context else 0)
        self.A_inv = [np.eye(d) / ridge for _ in range(2)]
        self.b = [np.zeros(d) for _ in range(2)]
        self.frozen = False
        self.n_updates = [0, 0]

    def _phi(self, x, st):
        parts = [np.ones(1), self._x(x)]
        if self.budget_in_context:
            parts.append(st.as_features())
        return np.concatenate(parts)

    def _ucb(self, phi, arm):
        mean = float(phi @ (self.A_inv[arm] @ self.b[arm]))
        if self.frozen or self.alpha == 0:
            return mean
        return mean + self.alpha * math.sqrt(float(phi @ self.A_inv[arm] @ phi))

    def score(self, x, st):
        phi = self._phi(x, st)
        return self._ucb(phi, 1) - self._ucb(phi, 0)

    def static_scores(self, X):
        if not self.frozen or self.budget_in_context:
            return None
        Xf = np.hstack([np.ones((len(X), 1)), self._x(X)])
        return Xf @ (self.A_inv[1] @ self.b[1]) - Xf @ (self.A_inv[0] @ self.b[0])

    def update(self, x, st, escalated, reward):
        if self.frozen:
            return
        arm, phi = int(escalated), self._phi(x, st)
        v = self.A_inv[arm] @ phi  # Sherman-Morrison rank-one update of A^-1
        self.A_inv[arm] = self.A_inv[arm] - np.outer(v, v) / (1.0 + phi @ v)
        self.b[arm] = self.b[arm] + reward * phi
        self.n_updates[arm] += 1

    def freeze(self):
        self.frozen = True
        return self


def oracle_escalations(order, rates, small_correct, large_correct):
    """In each block, escalate (up to the allowance) the questions the small model gets
    wrong and the large model gets right."""
    esc = np.zeros(len(order), dtype=bool)
    for rate, block in blocks(order, rates):
        helpful = block[(small_correct[block] == 0) & (large_correct[block] == 1)]
        esc[helpful[:allowance(rate, len(block))]] = True
    return esc
