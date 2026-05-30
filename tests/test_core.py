import numpy as np

from genrl import EarlyStopping, GALearner
from genrl.core import Callback


class _CountingCallback(Callback):
    def __init__(self) -> None:
        self.before_fit_calls = 0
        self.after_epoch_calls = 0
        self.after_fit_calls = 0

    def before_fit(self, learner) -> None:
        self.before_fit_calls += 1

    def after_epoch(self, learner) -> None:
        self.after_epoch_calls += 1

    def after_fit(self, learner) -> None:
        self.after_fit_calls += 1


def _sphere(g: np.ndarray) -> float:
    return -float(np.sum(g**2))


def test_callback_events_fire():
    cb = _CountingCallback()
    learn = GALearner(_sphere, n_genes=2, pop_size=10, seed=0, callbacks=[cb])
    learn.fit(generations=5)
    assert cb.before_fit_calls == 1
    assert cb.after_fit_calls == 1
    assert cb.after_epoch_calls == 5


def test_early_stopping_cancels_fit():
    # min mode on a metric that never improves -> stops after `patience`.
    cb = EarlyStopping(monitor="best_fitness", patience=3, mode="min")
    learn = GALearner(_sphere, n_genes=2, pop_size=10, seed=0, callbacks=[cb])
    learn.fit(generations=100)
    # best_fitness is non-decreasing, so under mode="min" it never improves and
    # we stop early well before 100 generations.
    assert len(learn.history) < 100


def test_history_records_epoch_index():
    learn = GALearner(_sphere, n_genes=2, pop_size=10, seed=0)
    learn.fit(generations=4)
    assert [h["epoch"] for h in learn.history] == [0.0, 1.0, 2.0, 3.0]
