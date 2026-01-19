from importlib.metadata import version

__version__ = version("epgf")

from .model import EpiModel, LogLikelihood, Predict
from .inference import LogPosterior, hmc_sampling, map_estimate
from .inference import NormalLogPrior, LogGammaLogPrior, LaplaceLogPrior, Matern3halfLogPrior # Deprecated
from .inference import LogGammaLogDensity, LaplaceLogDensity, NormalLogDensity, Matern3halfLogDensity
from .utils import stack_bcoo, mixture_cumulants

__all__ = [
    # model
    'EpiModel',
    'LogLikelihood',
    'Predict',
    # inference
    'LogPosterior',
    'hmc_sampling',
    'map_estimate',
    'NormalLogPrior',
    'LogGammaLogPrior',
    'LaplaceLogPrior',
    'Matern3halfLogPrior',
    'NormalLogDensity',
    'LogGammaLogDensity',
    'LaplaceLogDensity',
    'Matern3halfLogDensity',
    # utils
    'stack_bcoo',
    'mixture_cumulants',
]
