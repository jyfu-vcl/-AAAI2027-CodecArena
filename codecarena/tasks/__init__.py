"""Task registrations."""

from codecarena.tasks import pairwise_aspect_bt as _pairwise_aspect_bt  # noqa: F401
from codecarena.tasks import pairwise_aspect_bt_think as _pairwise_aspect_bt_think  # noqa: F401
from codecarena.tasks import pairwise_aspect_bt_think_prefill as _pairwise_aspect_bt_think_prefill  # noqa: F401
from codecarena.tasks import pairwise_bt as _pairwise_bt  # noqa: F401

__all__ = ["_pairwise_bt", "_pairwise_aspect_bt", "_pairwise_aspect_bt_think", "_pairwise_aspect_bt_think_prefill"]
