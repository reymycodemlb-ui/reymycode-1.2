"""Progress-logging callbacks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genrl.core.callback import Callback

if TYPE_CHECKING:
    from genrl.core.learner import Learner


class ProgressLogger(Callback):
    """Print epoch metrics every ``every`` epochs."""

    order = 100

    def __init__(self, every: int = 1) -> None:
        self.every = max(1, every)

    def after_epoch(self, learner: Learner) -> None:
        if learner.epoch % self.every != 0 and learner.epoch != learner.n_epochs - 1:
            return
        parts = [f"{k}={v:.4f}" for k, v in learner.metrics.items()]
        print(f"epoch {learner.epoch:>4} | " + " | ".join(parts))
