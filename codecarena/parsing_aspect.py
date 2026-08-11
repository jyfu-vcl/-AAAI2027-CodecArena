"""Parse facet scores from model responses."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ASPECTS = ["identity", "objects", "text", "texture", "temporal"]


@dataclass
class AspectVerdict:
    a_scores: dict = field(default_factory=dict)   # aspect -> float|None
    b_scores: dict = field(default_factory=dict)
    avg_a: float | None = None
    avg_b: float | None = None
    parse_failed: bool = False
    raw_response: str = ""

    @property
    def winner(self) -> str:
        if self.avg_a is None or self.avg_b is None:
            return "tie"
        if self.avg_a > self.avg_b:
            return "A"
        if self.avg_b > self.avg_a:
            return "B"
        return "tie"


def _val_re(side: str, aspect: str) -> re.Pattern:
    return re.compile(rf"{side}_{aspect}\s*:\s*(NA|[0-9]*\.?[0-9]+)", re.IGNORECASE)


def _present_scores(text: str, side: str) -> dict:
    out = {}
    for a in ASPECTS:
        ms = list(_val_re(side, a).finditer(text))
        if not ms:
            out[a] = None
            continue
        tok = ms[-1].group(1).strip().lower()
        if tok == "na":
            out[a] = None
            continue
        try:
            out[a] = max(0.0, min(1.0, float(tok)))
        except ValueError:
            out[a] = None
    return out


def _avg(scores: dict) -> float | None:
    present = [v for v in scores.values() if v is not None]
    return sum(present) / len(present) if present else None


def parse_aspect_verdict(text: str) -> AspectVerdict:
    if not isinstance(text, str) or not text:
        return AspectVerdict(parse_failed=True, raw_response=text or "")
    a = _present_scores(text, "A")
    b = _present_scores(text, "B")
    avg_a, avg_b = _avg(a), _avg(b)
    failed = avg_a is None or avg_b is None  # each side needs >=1 present sub-score
    return AspectVerdict(a_scores=a, b_scores=b, avg_a=avg_a, avg_b=avg_b,
                         parse_failed=failed, raw_response=text)


def parse_single_aspect(text: str):
    """Returns (scores_dict, avg, parse_failed) for one reconstruction's 5 sub-scores."""
    if not isinstance(text, str) or not text:
        return {}, None, True
    out = {}
    for asp in ASPECTS:
        ms = list(re.finditer(rf"(?<![A-Za-z_]){asp}\s*:\s*[<*\"' ]*(NA|[0-9]*\.?[0-9]+)", text, re.IGNORECASE))
        if not ms:
            out[asp] = None
            continue
        tok = ms[-1].group(1).strip().lower()
        if tok == "na":
            out[asp] = None
        else:
            try:
                out[asp] = max(0.0, min(1.0, float(tok)))
            except ValueError:
                out[asp] = None
    avg = _avg(out)
    return out, avg, (avg is None)
