"""Output-format reward for pairwise verdicts."""

from __future__ import annotations

from codecarena.parsing import parse_bt_verdict
from codecarena.registry import REWARDS
from codecarena.rewards.utils import completion_text, matches_task

FORMAT_BONUS = 0.1


@REWARDS.register("format")
def format_reward(prompts=None, completions=None, *, task=None, **kwargs) -> list:
    """+FORMAT_BONUS for a parseable verdict, else 0.0. ``None`` for rows whose
    task this reward does not handle (here: applies to all tasks)."""
    completions = completions or []
    tasks = task if task is not None else [None] * len(completions)
    out: list = []
    for comp, t in zip(completions, tasks):
        if not matches_task(t, None):  # None => task-agnostic
            out.append(None)
            continue
        verdict = parse_bt_verdict(completion_text(comp))
        out.append(0.0 if verdict.parse_failed else FORMAT_BONUS)
    return out
