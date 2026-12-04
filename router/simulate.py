"""Replay the cached outputs as a question stream under block budgets.

No model is called. Each decision picks which cached label counts. During LinUCB training
the router is told only the reward of the action it chose (partial feedback); the reward
weighs accuracy, compute and budget pressure (router/reward.py).
"""
import math

import numpy as np

from . import config
from .budget import BudgetState, allowance, blocks, schedule_rates
from .reward import step_reward, stream_rewards


def threshold_stream(scores, cutoffs, order, rates):
    """run_stream for a fixed cut-off per budget level: a block escalates the first questions
    above its cut-off until the allowance runs out. Much faster than going question by question."""
    esc = np.zeros(len(order), dtype=bool)
    for rate, block in blocks(order, rates):
        wanted = block[scores[block] > cutoffs.get(rate, 0.0)]
        esc[wanted[:allowance(rate, len(block))]] = True
    return esc


def run_stream(router, X, small_correct, large_correct, order, rates, learn=False, static=None,
               cost=None):
    """Route questions in `order`; returns the escalation mask indexed by question.
    `cost` (escalation cost per question) is only used when learning."""
    if static is not None and not learn and not router.kappa:
        return threshold_stream(static, router.cutoffs, order, rates)
    router.reset()
    esc = np.zeros(len(X), dtype=bool)
    for rate, block in blocks(order, rates):
        left = allowance(rate, len(block))
        for position, i in enumerate(block):
            st = BudgetState(rate, left, len(block) - position)
            escalate = left > 0 and router.decide(X[i], st, None if static is None else static[i])
            if escalate:
                left -= 1
            if learn:
                c = 1.0 if cost is None else cost[i]
                router.update(X[i], st, escalate, step_reward(escalate, small_correct[i], large_correct[i], c, st))
            esc[i] = escalate
    return esc


def accuracy(esc, small_correct, large_correct):
    return float(np.where(esc, large_correct, small_correct).mean())


def train_linucb(router, X, small_correct, large_correct, cost=None):
    """Online passes over the training split under random budget schedules, then freeze."""
    rng = np.random.default_rng(config.SEED)
    router.cutoffs = {r: 0.0 for r in config.BUDGET_LEVELS}  # escalate when the UCB reward gain > 0
    router.kappa = 0.1
    for _ in range(config.LINUCB_TRAIN_EPOCHS):
        run_stream(router, X, small_correct, large_correct, rng.permutation(len(X)),
                   schedule_rates("random", len(X), rng), learn=True, cost=cost)
    return router.freeze()


def cutoff_grid(router, X, static):
    """The cut-offs to try: evenly spaced quantiles of the router's scores."""
    if static is None:
        rate = config.BUDGET_LEVELS[len(config.BUDGET_LEVELS) // 2]
        neutral = BudgetState(rate, int(rate * config.BLOCK_SIZE), config.BLOCK_SIZE)
        static = np.array([router.score(x, neutral) for x in X])
    grid = np.unique(np.quantile(static[np.isfinite(static)], np.linspace(0, 1, config.CUTOFF_GRID_SIZE)))
    return np.concatenate([[grid[0] - 1e-6], grid])  # the first one means "escalate whenever allowed"


def tune_cutoffs(router, X, small_correct, large_correct, cost=None, kappas=(0.0,),
                 objective=config.TUNE_OBJECTIVE):
    """Validation only. For each kappa: pick c[rate] per budget level on constant-rate streams
    (middle of any tied plateau); keep the kappa with the best result on mixed schedules.
    objective = "reward" (mean weighted reward, needs `cost`) or "accuracy"."""
    n, tries = len(X), config.N_TUNE_ORDERINGS
    n_blocks = math.ceil(n / config.BLOCK_SIZE)
    static = router.static_scores(X)
    grid = cutoff_grid(router, X, static)
    rng = np.random.default_rng(config.SEED + 1)
    orders = [rng.permutation(n) for _ in range(tries)]
    mixed = [schedule_rates("random", n, rng) for _ in range(tries)]

    def result(rates_per_order):
        """Mean accuracy or reward of the router as it is set now, over the tuning orders."""
        values = []
        for order, rates in zip(orders, rates_per_order):
            esc = run_stream(router, X, small_correct, large_correct, order, rates, static=static)
            if objective == "reward":
                values.append(stream_rewards(esc, order, rates, small_correct, large_correct, cost).mean())
            else:
                values.append(accuracy(esc, small_correct, large_correct))
        return np.mean(values)

    best = None
    for kappa in kappas:
        router.kappa, cutoffs = kappa, {}
        for rate in config.BUDGET_LEVELS:
            results = []
            for c in grid:
                router.cutoffs = {rate: c}
                results.append(result([[rate] * n_blocks] * tries))
            ties = np.flatnonzero(np.asarray(results) >= max(results) - 1e-12)
            cutoffs[rate] = float(grid[ties[len(ties) // 2]])
        router.cutoffs = cutoffs
        score = result(mixed)
        if best is None or score > best["val_mixed"] + 1e-12:
            best = {"kappa": kappa, "cutoffs": dict(cutoffs), "objective": objective, "val_mixed": float(score)}
    router.kappa, router.cutoffs = best["kappa"], best["cutoffs"]
    return best
