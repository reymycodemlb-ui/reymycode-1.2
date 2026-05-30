"""Callback system shared by genetic and reinforcement-learning learners.

The design is inspired by fastai's layered callback API: training loops emit
named *events* (``before_fit``, ``after_epoch`` ...) and callbacks may react to
any subset of them. Unlike fastai, events are dispatched through explicit,
fully typed methods rather than dynamic attribute lookup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genrl.core.learner import Learner


class CancelFitException(Exception):
    """Raised by a callback to stop the whole ``fit`` loop early."""


class CancelEpochException(Exception):
    """Raised by a callback to skip the rest of the current epoch."""


class Callback:
    """Base class for all callbacks.

    Subclasses override the event hooks they care about. ``order`` controls the
    execution order relative to other callbacks (lower runs first).
    """

    order: int = 0

    def before_fit(self, learner: Learner) -> None:  # noqa: B027 - intentional no-op hook
        """Called once before the optimisation loop starts."""

    def before_epoch(self, learner: Learner) -> None:  # noqa: B027
        """Called at the start of every epoch (generation or episode)."""

    def after_epoch(self, learner: Learner) -> None:  # noqa: B027
        """Called at the end of every epoch."""

    def after_fit(self, learner: Learner) -> None:  # noqa: B027
        """Called once after the optimisation loop finishes (always runs)."""
