"""genrl: a fastai-style high-level library for Genetic Algorithms and RL.

Top-level imports expose the most common entry points::

    from genrl import GALearner, REINFORCELearner, DQNLearner
"""

from genrl.callbacks import EarlyStopping, ProgressLogger
from genrl.core import Callback, Learner
from genrl.genetic import GALearner, Population
from genrl.rl import DQNLearner, REINFORCELearner

__version__ = "0.1.0"

__all__ = [
    "GALearner",
    "Population",
    "REINFORCELearner",
    "DQNLearner",
    "Learner",
    "Callback",
    "ProgressLogger",
    "EarlyStopping",
    "__version__",
]
