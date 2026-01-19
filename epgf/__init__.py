from importlib.metadata import version

__version__ = version("epgf")

from .model import EpiModel, LogLikelihood, Predict
from .inference import LogPosterior, hmc_sampling, map_estimate
from .inference import NormalLogPrior, LogGammaLogPrior, LaplaceLogPrior, Matern3halfLogPrior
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
    # utils
    'stack_bcoo',
    'mixture_cumulants',
]
