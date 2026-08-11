"""Bradley-Terry reward for pairwise choices."""

from __future__ import annotations

import math

from codecarena.parsing import parse_bt_verdict
from codecarena.registry import REWARDS
from codecarena.rewards.utils import completion_text, matches_task

ACCEPT = {"pairwise_bt"}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@REWARDS.register("bt")
def bt_reward(prompts=None, completions=None, *, bt_a=None, bt_b=None, task=None,
              **kwargs) -> list:
    """BT-probability reward (see module docstring). Returns ``None`` for rows
    whose task is not ``pairwise_bt`` so multi-task mixtures aggregate cleanly."""
    completions = completions or []
    n = len(completions)
    bt_a = bt_a if bt_a is not None else [0.0] * n
    bt_b = bt_b if bt_b is not None else [0.0] * n
    tasks = task if task is not None else ["pairwise_bt"] * n

    out: list = []
    for comp, sa, sb, t in zip(completions, bt_a, bt_b, tasks):
        if not matches_task(t, ACCEPT):
            out.append(None)
            continue
        verdict = parse_bt_verdict(completion_text(comp))
        if verdict.parse_failed:
            out.append(0.0)
        elif verdict.rating > 0:           # chose B
            out.append(_sigmoid(float(sb) - float(sa)))
        elif verdict.rating < 0:           # chose A
            out.append(_sigmoid(float(sa) - float(sb)))
        else:                              # tie
            out.append(0.5)
    return out
