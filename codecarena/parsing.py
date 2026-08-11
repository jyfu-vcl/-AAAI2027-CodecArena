"""Parse pairwise Bradley-Terry verdicts."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass
class BTVerdict:
    rating: int            # signed margin in [-5, 5]; + => B better (as presented)
    confidence: int        # 1..5
    semantic_failure_A: bool
    semantic_failure_B: bool
    reason: str
    raw_response: str
    parse_failed: bool = False

    @property
    def winner(self) -> str:
        if self.rating > 0:
            return "B"
        if self.rating < 0:
            return "A"
        return "tie"


_RATING_RE = re.compile(r"RATING\s*:\s*(-?\d+)", re.IGNORECASE)
_BETTER_RE = re.compile(r"BETTER\s*:\s*(A|B|tie)", re.IGNORECASE)
_MARGIN_RE = re.compile(r"MARGIN\s*:\s*(\d+)", re.IGNORECASE)
_CONF_RE = re.compile(r"CONFIDENCE\s*:\s*(\d+)", re.IGNORECASE)
_SF_A_RE = re.compile(r"SEMANTIC[_\s]*(?:FAIL|ERROR)\w*[_\s]*A\s*:\s*(\w+)", re.IGNORECASE)
_SF_B_RE = re.compile(r"SEMANTIC[_\s]*(?:FAIL|ERROR)\w*[_\s]*B\s*:\s*(\w+)", re.IGNORECASE)


def _last_match(pattern: re.Pattern, text: str):
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def _yes_no(s: str) -> bool | None:
    s = s.strip().lower()
    if s in ("yes", "true", "y", "1"):
        return True
    if s in ("no", "false", "n", "0"):
        return False
    return None


def _failed(raw: str) -> BTVerdict:
    return BTVerdict(
        rating=0, confidence=1,
        semantic_failure_A=False, semantic_failure_B=False,
        reason="parse_failed", raw_response=raw, parse_failed=True,
    )


def parse_bt_verdict(text: str) -> BTVerdict:
    """Parse a model response. NEVER raises — returns ``parse_failed=True`` on
    malformed output. ``rating`` sign convention: ``-`` => A better, ``+`` => B
    better, as the videos were presented to the model."""
    if not isinstance(text, str) or not text:
        return _failed(text or "")

    # Preferred: BETTER: <A|B|tie> + MARGIN: <0-5> (models name the winner more
    # reliably than they sign an integer). Fall back to a signed RATING: line.
    m_better = _last_match(_BETTER_RE, text)
    m_margin = _last_match(_MARGIN_RE, text)
    m_rating = _last_match(_RATING_RE, text)
    if m_better:
        side = m_better.group(1).lower()
        margin = 3
        if m_margin:
            try:
                margin = max(0, min(5, int(m_margin.group(1))))
            except ValueError:
                pass
        if side == "tie" or margin == 0:
            rating = 0
        elif side == "a":
            rating = -margin
        else:
            rating = margin
    elif m_rating:
        try:
            rating = max(-5, min(5, int(m_rating.group(1))))
        except ValueError:
            return _failed(text)
    else:
        return _failed(text)

    m_conf = _last_match(_CONF_RE, text)
    confidence = 3
    if m_conf:
        try:
            c = int(m_conf.group(1))
            if 1 <= c <= 5:
                confidence = c
        except ValueError:
            pass

    def _flag(pat):
        m = _last_match(pat, text)
        v = _yes_no(m.group(1)) if m else None
        return False if v is None else v

    return BTVerdict(
        rating=rating, confidence=confidence,
        semantic_failure_A=_flag(_SF_A_RE), semantic_failure_B=_flag(_SF_B_RE),
        reason=text.strip()[:1500], raw_response=text, parse_failed=False,
    )
