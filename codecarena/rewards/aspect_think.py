"""Reward structured reasoning followed by valid facet scores."""
from __future__ import annotations

import re

from codecarena.parsing_aspect import parse_aspect_verdict
from codecarena.registry import REWARDS
from codecarena.rewards.utils import completion_text, matches_task

ACCEPT = {"pairwise_aspect_bt"}
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_MIN_THINK_CHARS = 30


@REWARDS.register("think_format")
def think_format(prompts=None, completions=None, *, task=None, **kwargs) -> list:
    completions = completions or []
    tasks = task if task is not None else ["pairwise_aspect_bt"] * len(completions)
    res = []
    for comp, t in zip(completions, tasks):
        if not matches_task(t, ACCEPT):
            res.append(None)
            continue
        text = completion_text(comp) or ""
        tm = _THINK_RE.search(text)
        if not tm or len(tm.group(1).strip()) < _MIN_THINK_CHARS:
            res.append(0.0)
            continue
        am = _ANSWER_RE.search(text, tm.end())          # <answer> must come after </think>
        scores_ok = am is not None and not parse_aspect_verdict(am.group(1)).parse_failed
        res.append(1.0 if scores_ok else 0.3)
    return res
