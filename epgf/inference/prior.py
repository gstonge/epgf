"""
Prior distribution factories for Bayesian inference.

The module provides function factories that create log-prior functions
optimized with JAX for efficient automatic differentiation and JIT compilation.

Functions:
    LogGammaLogPrior: Factory for log-gamma prior (for log-transformed positive parameters)
    LaplaceLogPrior: Factory for Laplace prior
    NormalLogPrior: Factory for normal prior
"""

import jax
import jax.numpy as jnp
from ..model.base import ParamName


def LogGammaLogPrior(key: ParamName, shape: float, scale: float):
    """
    Create a log-gamma prior for a single parameter.

    This represents a prior distribution for a log-transformed positive parameter.
    If X ~ Gamma(shape, scale), then Y = log(X) follows this distribution.

    Parameters
    ----------
    key : ParamName
        Name of the parameter in the infer_params dict
    shape : float
        Shape parameter (alpha > 0)
    scale : float
        Scale parameter (theta > 0)

    Returns
    -------
    logprior : callable
        JIT-compiled function with signature logprior(infer_params) -> scalar

    Examples
    --------
    >>> logprior_beta = LogGammaLogPrior('log_beta', shape=2.0, scale=1.0)
    >>> lp = logprior_beta({'log_beta': 0.5})
    """
    def logprior(infer_params):
        return (-jax.scipy.special.gammaln(shape) - shape * jnp.log(scale) +
                shape * infer_params[key] - jnp.exp(infer_params[key])/scale)

    return jax.jit(logprior)


def LaplaceLogPrior(key: ParamName, loc: float, scale: float):
    """
    Create a Laplace prior for a single parameter.

    Parameters
    ----------
    key : ParamName
        Name of the parameter in the infer_params dict
    loc : float
        Location parameter (center)
    scale : float
        Scale parameter (spread > 0)

    Returns
    -------
    logprior : callable
        JIT-compiled function with signature logprior(infer_params) -> scalar

    Examples
    --------
    >>> logprior_alpha = LaplaceLogPrior('alpha', loc=0.0, scale=1.0)
    >>> lp = logprior_alpha({'alpha': 0.5})
    """
    def logprior(infer_params):
        return -jnp.log(2 * scale) - jnp.abs(infer_params[key] - loc) / scale

    return jax.jit(logprior)


def NormalLogPrior(key: ParamName, mean: float, std: float):
    """
    Create a normal prior for a single parameter.

    Parameters
    ----------
    key : ParamName
        Name of the parameter in the infer_params dict
    mean : float
        Mean parameter
    std : float
        Standard deviation parameter (> 0)

    Returns
    -------
    logprior : callable
        JIT-compiled function with signature logprior(infer_params) -> scalar

    Examples
    --------
    >>> logprior_gamma = NormalLogPrior('gamma', mean=0.0, std=1.0)
    >>> lp = logprior_gamma({'gamma': 0.5})
    """
    def logprior(infer_params):
        return (-0.5 * jnp.log(2 * jnp.pi) - jnp.log(std) -
                0.5 * ((infer_params[key] - mean) / std)**2)

    return jax.jit(logprior)
