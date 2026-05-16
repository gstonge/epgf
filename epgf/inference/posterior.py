"""
Posterior distribution factory for epidemic inference.

This module provides a factory to create log-posterior functions by combining
a log-likelihood function with log-density functions. The resulting function
is JIT-compiled for efficient computation in optimization and sampling algorithms.

Functions:
    LogPosterior: Factory function to create log-posterior
"""

import jax
import jax.numpy as jnp

from ..model.base import ParamName


def LogPosterior(model, data, loglikelihood, *logdensities):
    """
    Create a log-posterior function.

    Factory function that combines a log-likelihood function with log-density
    functions (representing priors and hyperpriors) to create an unnormalized
    log-posterior function.

    Parameters
    ----------
    model : Model
        Model used to build the merged parameter dict (fixed parameters and
        virtual parameter resolver) passed to the log-densities.
    data : array-like or ParamName
        Observed data fed to the likelihood. Either a fixed array captured at
        factory time, or a ``ParamName`` looked up in the merged
        ``fixed | infer | virtual`` dict at call time. Using a ``ParamName``
        that resolves to a virtual parameter lets inferable parameters be
        spliced into the data slot (joint inference over parameters and
        latent "data-like" variables).
    loglikelihood : callable
        Log-likelihood function with signature
        ``loglikelihood(infer_params, data) -> scalar``.
    *logdensities : callable
        Variable number of log-density functions (priors and hyperpriors),
        each with signature ``logdensity(params) -> scalar``.

    Returns
    -------
    logposterior : callable
        JIT-compiled unnormalized log-posterior function with signature
        ``logposterior(infer_params) -> scalar``.
        Computes ``log(likelihood) + sum(log(densities))``.

    Examples
    --------
    >>> from epgf.model.likelihood import LogLikelihood
    >>> from epgf.inference.density import NormalLogDensity, LogGammaLogDensity
    >>>
    >>> loglikelihood = LogLikelihood(model, surrogate='lognormal')
    >>> logdensity_beta = LogGammaLogDensity('log_beta', shape=2.0, scale=1.0)
    >>> logdensity_gamma = NormalLogDensity('gamma', mean=0.0, std=1.0)
    >>>
    >>> logposterior = LogPosterior(model, data, loglikelihood,
    ...                             logdensity_beta, logdensity_gamma)
    >>> lp = logposterior(infer_params)
    >>> grad_lp = jax.grad(logposterior)(infer_params)
    """
    data_is_param = isinstance(data, ParamName)
    fixed_params = model.get_fixed_params()
    virtual_params_resolver = model.virtual_params_resolver

    def logposterior(infer_params):
        params = fixed_params | infer_params | virtual_params_resolver(infer_params)
        data_eff = params[data] if data_is_param else data
        ll = loglikelihood(infer_params, data_eff)
        if logdensities:
            lp = jnp.sum(jnp.array([logdensity(params) for logdensity in logdensities]))
        else:
            lp = 0.0
        return ll + lp

    return jax.jit(logposterior)
