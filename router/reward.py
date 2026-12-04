"""Weighted reward with three metrics (adviser's direction, Oct 13).

Per question, with weights from config:
  keep the small answer   W_ACCURACY * small_correct
  escalate                W_ACCURACY * large_correct - W_COMPUTE * cost - W_BUDGET * pressure
  sampled answers         - W_COMPUTE * sample_cost, whichever way the question goes

cost      large-model tokens of this question / mean large-model tokens on train, so the
          average escalation costs about 1 and long answers cost more.
pressure  how far the block is spending ahead of its allowance:
          max(0, 1 - pace / rate), where pace = escalations left / questions left.
          0 while the block spends at or below its rate; near 1 when the allowance is almost
          gone with many questions still to come.

sample_cost  one sampled small-model answer, scaled to the same unit by the size of the models.
          Five samples cost about one escalation.

LinUCB learns from this reward and it is reported next to accuracy. Cut-offs are tuned for
accuracy unless ROUTER_TUNE_OBJECTIVE=reward. Latency is reported but not rewarded.
"""
import numpy as np

from . import config
from .budget import allowance, blocks


def pressure(st):
    return max(0.0, 1.0 - st.pace / st.rate) if st.rate > 0 else 1.0


def step_reward(escalated, small_correct, large_correct, cost, st):
    if not escalated:
        return config.W_ACCURACY * small_correct
    return (config.W_ACCURACY * large_correct - config.W_COMPUTE * cost
            - config.W_BUDGET * pressure(st))


def stream_rewards(esc, order, rates, small_correct, large_correct, cost, sample_cost=0.0):
    """Each question's reward for a finished run (escalation mask indexed by question), with
    the budget state at the moment it was routed. sample_cost is paid on every question that
    was sampled, escalated or not."""
    out = np.where(esc, config.W_ACCURACY * np.asarray(large_correct) - config.W_COMPUTE * np.asarray(cost),
                   config.W_ACCURACY * np.asarray(small_correct))
    for rate, block in blocks(order, rates):
        spent = np.concatenate([[0], np.cumsum(esc[block])[:-1]])
        pace = (allowance(rate, len(block)) - spent) / (len(block) - np.arange(len(block)))
        out[block] -= config.W_BUDGET * esc[block] * np.maximum(0.0, 1.0 - pace / rate)
    return out - config.W_COMPUTE * sample_cost


def escalation_cost(large_tokens, train_mean_large_tokens):
    return np.asarray(large_tokens, float) / train_mean_large_tokens


def sample_cost(sample_tokens, train_mean_large_tokens):
    """Cost of one sampled small-model answer, in the same unit as escalation_cost."""
    ratio = config.MODEL_PARAMS["small"] / config.MODEL_PARAMS["large"]
    return ratio * np.asarray(sample_tokens, float) / train_mean_large_tokens
