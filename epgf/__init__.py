from importlib.metadata import version

__version__ = version("epgf")

from .model import EpiModel, LogLikelihood
from .inference import LogPosterior, hmc_sampling, map_estimate
from .inference import NormalLogPrior, LogGammaLogPrior, LaplaceLogPrior

__all__ = [
    '__version__',
    'EpiModel',
    'LogLikelihood',
    'LogPosterior',
    'hmc_sampling',
    'NormalLogPrior',
    'LogGammaLogPrior',
]
