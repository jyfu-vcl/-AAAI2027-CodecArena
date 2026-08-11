"""Shared helpers for reward functions."""

from __future__ import annotations


def completion_text(completion) -> str:
    """Extract text from a TRL completion."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text", ""))
        return "\n".join(parts)
    return str(completion)


def matches_task(row_task, accept: set[str] | None) -> bool:
    """Return whether a reward accepts the row's task."""
    if accept is None:
        return True
    return row_task in accept
