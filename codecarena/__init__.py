"""CodecArena training package."""

from codecarena.registry import PROMPTS, REWARDS, TASKS, Registry  # noqa: F401

from codecarena import prompts as _prompts  # noqa: F401,E402
from codecarena import rewards as _rewards  # noqa: F401,E402
from codecarena import tasks as _tasks  # noqa: F401,E402

__all__ = ["TASKS", "PROMPTS", "REWARDS", "Registry"]
