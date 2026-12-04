"""Learned scorers and forward selection of signal families (Dr. Sultan's direction).

Model kinds: logistic (linear), gbt (gradient-boosted trees), mlp (one hidden layer of 32).
Targets:
  small  P(small correct); score = 1 - P            "is the small answer wrong?"
  gain   P(large correct) - P(small correct)         "how much would escalating help?"
  helps  P(small wrong and large right)               "is this a question to escalate?"
The decision rule and budget handling stay in policies.Router, so every scorer is
compared under the same budget protocol.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import FAMILIES, FAMILY_INFO, PRIOR_SETS, family_columns
from .policies import Router

MODEL_KINDS = ("logistic", "gbt", "mlp")
TARGETS = ("small", "gain", "helps")


def make_estimator(kind):
    if kind == "logistic":
        model = LogisticRegression(C=1.0, max_iter=2000)
    elif kind == "gbt":
        model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                               l2_regularization=1.0, random_state=config.SEED)
    else:
        model = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000,
                              early_stopping=True, random_state=config.SEED)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def _fit(kind, X, y):
    """A fitted model, or just the mean when y has one value (a small CV fold can)."""
    return float(y.mean()) if y.min() == y.max() else make_estimator(kind).fit(X, y)


def _prob(model, X):
    return np.full(len(X), model) if isinstance(model, float) else model.predict_proba(X)[:, 1]


class Scorer:
    def __init__(self, kind="logistic", target="small"):
        assert kind in MODEL_KINDS and target in TARGETS
        self.kind, self.target = kind, target

    def fit(self, X, S, L):
        S, L = np.asarray(S), np.asarray(L)
        if self.target == "small":
            self.m = [_fit(self.kind, X, S)]
        elif self.target == "gain":
            self.m = [_fit(self.kind, X, S), _fit(self.kind, X, L)]
        else:
            self.m = [_fit(self.kind, X, (1 - S) * L)]
        return self

    def score(self, X):
        if self.target == "small":
            return 1.0 - _prob(self.m[0], X)
        if self.target == "gain":
            return _prob(self.m[1], X) - _prob(self.m[0], X)
        return _prob(self.m[0], X)


class ScorerRouter(Router):
    def __init__(self, scorer, feature_idx, name="scorer"):
        super().__init__(feature_idx)
        self.scorer, self.name = scorer, name

    def static_scores(self, X):
        return self.scorer.score(self._x(np.atleast_2d(X)))


def escalation_accuracy(scores, S, L, rates=config.BUDGET_LEVELS):
    """Accuracy when the top-scored share of questions is escalated, averaged over the
    budget levels. A fast summary of how well a score ranks questions."""
    S, L = np.asarray(S, float), np.asarray(L, float)
    cum = np.concatenate([[0.0], np.cumsum((L - S)[np.argsort(-np.asarray(scores), kind="stable")])])
    return float(np.mean([S.mean() + cum[int(round(r * len(S)))] / len(S) for r in rates]))


def cv_score(X, S, L, kind="logistic", target="small", folds=5):
    """Out-of-fold escalation accuracy on the training split only."""
    oof = np.zeros(len(X))
    skf = StratifiedKFold(folds, shuffle=True, random_state=config.SEED)
    for tr, te in skf.split(X, np.asarray(S) * 2 + np.asarray(L)):
        oof[te] = Scorer(kind, target).fit(X[tr], S[tr], L[tr]).score(X[te])
    return escalation_accuracy(oof, S, L)


def forward_select(df, families, S, L, min_gain=0.001):
    """Add one signal family at a time while train-CV accuracy improves by >= min_gain.
    Returns the path [{"added", "families", "cv_acc"}, ...]."""
    chosen, path, best, remaining = [], [], -np.inf, list(families)
    while remaining:
        trials = [(cv_score(df[family_columns(chosen + [f])].to_numpy(float), S, L), f) for f in remaining]
        acc, fam = max(trials)
        if chosen and acc - best < min_gain:
            break
        chosen.append(fam)
        remaining.remove(fam)
        best = acc
        path.append({"added": fam, "families": list(chosen), "cv_acc": acc})
    return path


def free_families(families):
    return [f for f in families if FAMILY_INFO[f][1] == "free"]


def resolve_signal_set(name, train, families):
    """Columns for a named signal set: a PRIOR_SETS name, 'all', 'free', or a forward-selected
    combination ('combo_free' = zero-cost families only, 'combo_selected' = any family)."""
    if name in PRIOR_SETS:
        return list(PRIOR_SETS[name])
    if name == "proposal_plus_consistency":
        return list(PRIOR_SETS["proposal_v1"]) + list(FAMILIES["consistency"])
    if name == "proposal_plus_temperature":
        return list(PRIOR_SETS["proposal_v1"]) + list(FAMILIES["temperature"])
    if name == "proposal_plus_temperature_consistency":
        return list(PRIOR_SETS["proposal_v1"]) + list(FAMILIES["temperature"]) + list(FAMILIES["consistency"])
    if name.startswith("proposal_k"):  # the same with fewer samples, e.g. proposal_k2
        k = name[len("proposal_k"):]
        return list(PRIOR_SETS["proposal_v1"]) + [f"agree_k{k}", f"distinct_k{k}"]
    if name == "all":
        return family_columns(families)
    if name == "free":
        return family_columns(free_families(families))
    if name in ("combo_free", "combo_selected"):
        pool = free_families(families) if name == "combo_free" else families
        S, L = train.small_correct.to_numpy(), train.large_correct.to_numpy()
        return family_columns(forward_select(train, pool, S, L)[-1]["families"])
    raise ValueError(f"unknown signal set {name!r}; options: {list(PRIOR_SETS)} + "
                     "proposal_plus_consistency, proposal_plus_temperature, "
                     "proposal_plus_temperature_consistency, all, free, combo_free, combo_selected")


def families_of(cols):
    return sorted({f for f, fc in FAMILIES.items() if set(fc) & set(cols)})
