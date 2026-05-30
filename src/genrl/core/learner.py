"""Base learner that drives a callback-instrumented optimisation loop."""

from __future__ import annotations

from typing import Callable

from genrl.core.callback import (
    Callback,
    CancelEpochException,
    CancelFitException,
)


class Learner:
    """Generic optimisation loop shared by every learner in genrl.

    A ``Learner`` runs ``n_epochs`` epochs. The concrete meaning of an epoch is
    delegated to :meth:`run_epoch`, which subclasses implement (a generation for
    genetic algorithms, an episode for reinforcement learning). After each epoch
    the subclass records a dictionary of metrics via :meth:`log`.
    """

    def __init__(self, callbacks: list[Callback] | None = None) -> None:
        self.cbs: list[Callback] = list(callbacks or [])
        self.history: list[dict[str, float]] = []
        self.epoch: int = 0
        self.n_epochs: int = 0
        self.metrics: dict[str, float] = {}

    # -- callback management -------------------------------------------------
    def add_cb(self, cb: Callback) -> Learner:
        self.cbs.append(cb)
        return self

    def add_cbs(self, cbs: list[Callback]) -> Learner:
        for cb in cbs:
            self.add_cb(cb)
        return self

    @property
    def sorted_cbs(self) -> list[Callback]:
        return sorted(self.cbs, key=lambda cb: cb.order)

    def _before_fit(self) -> None:
        for cb in self.sorted_cbs:
            cb.before_fit(self)

    def _before_epoch(self) -> None:
        for cb in self.sorted_cbs:
            cb.before_epoch(self)

    def _after_epoch(self) -> None:
        for cb in self.sorted_cbs:
            cb.after_epoch(self)

    def _after_fit(self) -> None:
        for cb in self.sorted_cbs:
            cb.after_fit(self)

    # -- logging -------------------------------------------------------------
    def log(self, metrics: dict[str, float]) -> None:
        """Store the metrics produced during the current epoch."""
        self.metrics = dict(metrics)
        self.history.append({"epoch": float(self.epoch), **metrics})

    # -- training loop -------------------------------------------------------
    def run_epoch(self) -> dict[str, float]:
        """Run a single epoch and return its metrics. Must be overridden."""
        raise NotImplementedError

    def fit(self, n_epochs: int) -> Learner:
        self.n_epochs = n_epochs
        self._before_fit()
        try:
            for epoch in range(n_epochs):
                self.epoch = epoch
                self._before_epoch()
                try:
                    metrics = self.run_epoch()
                    self.log(metrics)
                except CancelEpochException:
                    pass
                self._after_epoch()
        except CancelFitException:
            pass
        finally:
            self._after_fit()
        return self


MetricFn = Callable[..., float]
