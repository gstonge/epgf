from importlib.metadata import version

__version__ = version("epgf")

from .model import EpiModel, LogLikelihood
from .inference import LogPosterior, hmc_sampling
from .inference import NormalLogPrior, LogGammaLogPrior

__all__ = [
    '__version__',
    'EpiModel',
    'LogLikelihood',
    'LogPosterior',
    'hmc_sampling',
    'NormalLogPrior',
    'LogGammaLogPrior',
]
