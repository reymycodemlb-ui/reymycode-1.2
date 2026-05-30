"""Early-stopping callback driven by a monitored metric."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genrl.core.callback import Callback, CancelFitException

if TYPE_CHECKING:
    from genrl.core.learner import Learner


class EarlyStopping(Callback):
    """Stop ``fit`` when a monitored metric stops improving.

    Args:
        monitor: Key in ``learner.metrics`` to watch.
        patience: Number of epochs without improvement before stopping.
        min_delta: Minimum change that counts as an improvement.
        mode: ``"max"`` to stop when the metric stops increasing, ``"min"`` for
            the opposite.
    """

    order = 90

    def __init__(
        self,
        monitor: str = "episode_return",
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'.")
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.wait = 0

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def after_epoch(self, learner: Learner) -> None:
        if self.monitor not in learner.metrics:
            return
        value = learner.metrics[self.monitor]
        if self._improved(value):
            self.best = value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                raise CancelFitException
