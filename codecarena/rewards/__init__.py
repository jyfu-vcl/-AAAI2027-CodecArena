"""Reward registrations."""

from codecarena.rewards import aspect as _aspect  # noqa: F401
from codecarena.rewards import aspect_think as _aspect_think  # noqa: F401
from codecarena.rewards import aspect_think_prefill as _aspect_think_prefill  # noqa: F401
from codecarena.rewards import bt as _bt  # noqa: F401
from codecarena.rewards import format as _format  # noqa: F401

__all__ = ["_bt", "_format", "_aspect", "_aspect_think", "_aspect_think_prefill"]
