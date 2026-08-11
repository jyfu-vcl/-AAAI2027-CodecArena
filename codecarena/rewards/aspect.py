"""Facet-aware GRPO rewards."""
from __future__ import annotations

import math

from codecarena.parsing_aspect import ASPECTS, parse_aspect_verdict
from codecarena.registry import REWARDS
from codecarena.rewards.utils import completion_text, matches_task

ACCEPT = {"pairwise_aspect_bt"}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _zip(completions, task, **cols):
    n = len(completions or [])
    tasks = task if task is not None else ["pairwise_aspect_bt"] * n
    out = {k: (v if v is not None else [None] * n) for k, v in cols.items()}
    return tasks, out


@REWARDS.register("format_aspect")
def format_aspect(prompts=None, completions=None, *, task=None, **kwargs) -> list:
    completions = completions or []
    tasks, _ = _zip(completions, task)
    res = []
    for comp, t in zip(completions, tasks):
        if not matches_task(t, ACCEPT):
            res.append(None); continue
        v = parse_aspect_verdict(completion_text(comp))
        res.append(0.0 if v.parse_failed else 0.1)
    return res


@REWARDS.register("bt_aspect")
def bt_aspect(prompts=None, completions=None, *, bt_a=None, bt_b=None, task=None, **kwargs) -> list:
    completions = completions or []
    tasks, c = _zip(completions, task, bt_a=bt_a, bt_b=bt_b)
    res = []
    for comp, sa, sb, t in zip(completions, c["bt_a"], c["bt_b"], tasks):
        if not matches_task(t, ACCEPT):
            res.append(None); continue
        v = parse_aspect_verdict(completion_text(comp))
        if v.parse_failed:
            res.append(0.0)
        elif v.winner == "A":
            res.append(_sigmoid(float(sa) - float(sb)))
        elif v.winner == "B":
            res.append(_sigmoid(float(sb) - float(sa)))
        else:
            res.append(0.5)
    return res


@REWARDS.register("score_reg")
def score_reg(prompts=None, completions=None, *, gt_a=None, gt_b=None, task=None, **kwargs) -> list:
    """1 - mean(|avg_side - gt_side|) over A,B. Regresses the model's averaged
    sub-score to the objective 6-metric mean (both in [0,1])."""
    completions = completions or []
    tasks, c = _zip(completions, task, gt_a=gt_a, gt_b=gt_b)
    res = []
    for comp, ga, gb, t in zip(completions, c["gt_a"], c["gt_b"], tasks):
        if not matches_task(t, ACCEPT):
            res.append(None); continue
        v = parse_aspect_verdict(completion_text(comp))
        if v.parse_failed or ga is None or gb is None:
            res.append(0.0); continue
        err = (abs(v.avg_a - float(ga)) + abs(v.avg_b - float(gb))) / 2.0
        res.append(max(0.0, 1.0 - err))
    return res


_DIM_BETA = 4.0   # sharpen the per-dim BT logits (model score gaps are in [-1,1])
_DIM_EPS = 0.3    # min GT aspect gap (0-5 scale) to count a dimension as a clear preference


@REWARDS.register("dim_bt")
def dim_bt(prompts=None, completions=None, *, aspect_a=None, aspect_b=None, task=None, **kwargs) -> list:
    """ANTI-HACK per-dimension BT: for each aspect where the GT aspect_scores give a
    clear A-vs-B preference, reward the model's per-dim score ordering matching it:
    mean_d sigmoid(beta * dim_pref[d] * (score_A[d] - score_B[d])). So no single
    sub-score can drive the result — every comparable dimension is checked.
    aspect_a/aspect_b are length-5 GT aspect vectors (ASPECTS order; <0 means absent)."""
    completions = completions or []
    tasks, c = _zip(completions, task, aspect_a=aspect_a, aspect_b=aspect_b)
    res = []
    for comp, ga, gb, t in zip(completions, c["aspect_a"], c["aspect_b"], tasks):
        if not matches_task(t, ACCEPT):
            res.append(None); continue
        v = parse_aspect_verdict(completion_text(comp))
        if v.parse_failed or ga is None or gb is None:
            res.append(0.0); continue
        terms = []
        for i, asp in enumerate(ASPECTS):
            gA, gB = ga[i], gb[i]
            if gA is None or gB is None or gA < 0 or gB < 0 or abs(gA - gB) <= _DIM_EPS:
                continue                       # aspect absent for a side, or no clear GT order
            pref = 1.0 if gA > gB else -1.0
            sA, sB = v.a_scores.get(asp), v.b_scores.get(asp)
            if sA is None or sB is None:
                terms.append(0.0)              # model dodged a GT-comparable dim -> penalize
            else:
                terms.append(_sigmoid(_DIM_BETA * pref * (sA - sB)))
        res.append(sum(terms) / len(terms) if terms else 0.5)
    return res
