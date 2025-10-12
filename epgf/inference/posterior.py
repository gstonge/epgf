"""
Posterior distribution factory for epidemic inference.

This module provides a factory to create log-posterior functions by combining
a log-likelihood function with log-prior functions. The resulting function
is JIT-compiled for efficient computation in optimization and sampling algorithms.

Functions:
    LogPosterior: Factory function to create log-posterior
"""

import jax
import jax.numpy as jnp


def LogPosterior(data, loglikelihood, *logpriors):
    """
    Create a log-posterior function.

    Factory function that combines a log-likelihood function with prior functions
    to create an unnormalized log-posterior function. The loglikelihood function
    should have custom gradients defined (e.g., via @jax.custom_vjp), which will
    be automatically used by JAX's autodiff when computing gradients of the posterior.

    Parameters
    ----------
    data : array-like
        Observed data to be passed to the likelihood function
    loglikelihood : callable
        Log-likelihood function with signature loglikelihood(infer_params, data) -> scalar
        Should have custom VJP defined for efficient gradients
    *logpriors : callable
        Variable number of log-prior functions, each with signature
        logprior(infer_params) -> scalar

    Returns
    -------
    logposterior : callable
        JIT-compiled unnormalized log-posterior function with signature
        logposterior(infer_params) -> scalar
        Computes log(likelihood) + sum(log(priors))

    Examples
    --------
    >>> from epgf.model.likelihood import LogLikelihood
    >>> from epgf.inference.prior import NormalLogPrior, LogGammaLogPrior
    >>>
    >>> # Create likelihood
    >>> loglikelihood = LogLikelihood(model, surrogate='lognormal')
    >>>
    >>> # Create priors
    >>> logprior_beta = LogGammaLogPrior('log_beta', shape=2.0, scale=1.0)
    >>> logprior_gamma = NormalLogPrior('gamma', mean=0.0, std=1.0)
    >>>
    >>> # Create posterior
    >>> logposterior = LogPosterior(data, loglikelihood, logprior_beta, logprior_gamma)
    >>>
    >>> # Use it
    >>> lp = logposterior(infer_params)
    >>> grad_lp = jax.grad(logposterior)(infer_params)
    """
    def logposterior(infer_params):
        ll = loglikelihood(infer_params, data)
        if logpriors:
            lp = jnp.sum(jnp.array([logprior(infer_params) for logprior in logpriors]))
        else:
            lp = 0.0
        return ll + lp

    return jax.jit(logposterior)
