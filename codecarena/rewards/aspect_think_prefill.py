"""Validate reasoning produced after an assistant prefill."""
from __future__ import annotations

import re

from codecarena.parsing_aspect import parse_aspect_verdict
from codecarena.registry import REWARDS
from codecarena.rewards.utils import completion_text, matches_task

ACCEPT = {"pairwise_aspect_bt"}
_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_MIN_THINK_CHARS = 30


@REWARDS.register("think_format_prefill")
def think_format_prefill(prompts=None, completions=None, *, task=None, **kwargs) -> list:
    completions = completions or []
    tasks = task if task is not None else ["pairwise_aspect_bt"] * len(completions)
    res = []
    for comp, t in zip(completions, tasks):
        if not matches_task(t, ACCEPT):
            res.append(None)
            continue
        text = completion_text(comp) or ""
        cm = _CLOSE_RE.search(text)                      # the prefilled <think> must be CLOSED
        if not cm or len(text[: cm.start()].strip()) < _MIN_THINK_CHARS:
            res.append(0.0)
            continue
        am = _ANSWER_RE.search(text, cm.end())          # <answer> must come after </think>
        scores_ok = am is not None and not parse_aspect_verdict(am.group(1)).parse_failed
        res.append(1.0 if scores_ok else 0.3)
    return res
