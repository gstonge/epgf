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


def LogPosterior(data, loglikelihood, *logdensities, model=None, data_transform=None):
    """
    Create a log-posterior function.

    Factory function that combines a log-likelihood function with log-density
    functions (representing priors and hyperpriors) to create an unnormalized
    log-posterior function.

    Parameters
    ----------
    data : array-like
        Observed data to be passed to the likelihood function
    loglikelihood : callable
        Log-likelihood function with signature loglikelihood(infer_params, data) -> scalar
    *logdensities : callable
        Variable number of log-density functions (priors and hyperpriors),
        each with signature logdensity(params) -> scalar
    model : Model, optional
        If provided, resolves virtual parameters and includes fixed parameters
        before passing to log-densities. Required when log-densities reference
        virtual parameters (e.g., log-transformed parameters).
    data_transform : callable, optional
        Optional callable with signature ``data_transform(params, data) -> data_eff``
        that produces the effective data passed to the likelihood. ``params`` is
        the merged dict (fixed | infer_params | virtual) when ``model`` is provided,
        otherwise it is ``infer_params``. Useful when some inferable parameters
        should be spliced into the data slot of the likelihood (joint inference
        over parameters and latent "data-like" variables).

    Returns
    -------
    logposterior : callable
        JIT-compiled unnormalized log-posterior function with signature
        logposterior(infer_params) -> scalar
        Computes log(likelihood) + sum(log(densities))

    Examples
    --------
    >>> from epgf.model.likelihood import LogLikelihood
    >>> from epgf.inference.density import NormalLogDensity, LogGammaLogDensity
    >>>
    >>> # Create likelihood
    >>> loglikelihood = LogLikelihood(model, surrogate='lognormal')
    >>>
    >>> # Create priors
    >>> logdensity_beta = LogGammaLogDensity('log_beta', shape=2.0, scale=1.0)
    >>> logdensity_gamma = NormalLogDensity('gamma', mean=0.0, std=1.0)
    >>>
    >>> # Create posterior (pass model to resolve virtual params)
    >>> logposterior = LogPosterior(data, loglikelihood, logdensity_beta, logdensity_gamma, model=model)
    >>>
    >>> # Use it
    >>> lp = logposterior(infer_params)
    >>> grad_lp = jax.grad(logposterior)(infer_params)
    """
    if model is not None:
        fixed_params = model.get_fixed_params()
        virtual_params_resolver = model.virtual_params_resolver

    def logposterior(infer_params):
        if model is not None:
            params = fixed_params | infer_params | virtual_params_resolver(infer_params)
        else:
            params = infer_params
        data_eff = data_transform(params, data) if data_transform is not None else data
        ll = loglikelihood(infer_params, data_eff)
        if logdensities:
            lp = jnp.sum(jnp.array([logdensity(params) for logdensity in logdensities]))
        else:
            lp = 0.0
        return ll + lp

    return jax.jit(logposterior)
