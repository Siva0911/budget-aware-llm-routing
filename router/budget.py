"""Block-wise escalation budgets.

The question stream is cut into blocks of BLOCK_SIZE. Block k allows
floor(rate_k * block length) escalations. The limit is hard and the same for every
policy: once it is used up, the small model's answer is kept. Unused budget does not
carry over to the next block.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import config


def schedule_rates(name, n_questions, rng=None):
    """The budget of each block. The "random" schedule needs rng."""
    n_blocks = math.ceil(n_questions / config.BLOCK_SIZE)
    pattern = config.SCHEDULES[name]
    if pattern is None:
        return [float(x) for x in rng.choice(config.BUDGET_LEVELS, size=n_blocks)]
    return [pattern[i % len(pattern)] for i in range(n_blocks)]


def blocks(order, rates):
    """Walk the stream one block at a time: yields (budget rate, questions in the block)."""
    for k, start in enumerate(range(0, len(order), config.BLOCK_SIZE)):
        yield rates[k], order[start:start + config.BLOCK_SIZE]


def allowance(rate, n_questions):
    return int(math.floor(rate * n_questions + 1e-9))


@dataclass
class BudgetState:
    rate: float          # this block's limit
    remaining_esc: int   # escalations still allowed in the block
    remaining_q: int     # questions left in the block, including the current one

    @property
    def pace(self):
        return self.remaining_esc / max(self.remaining_q, 1)

    def as_features(self):
        return np.array([self.pace, self.remaining_q / config.BLOCK_SIZE, self.rate])
