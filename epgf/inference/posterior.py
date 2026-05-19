"""
Posterior distribution factory for epidemic inference.

This module provides a factory to create log-posterior functions by summing
a collection of log-density terms (the log-likelihood is just one of them).
The resulting function is JIT-compiled for efficient computation in
optimization and sampling algorithms.

Functions:
    LogPosterior: Factory function to create log-posterior
"""

import jax
import jax.numpy as jnp


def LogPosterior(model, *logdensities):
    """
    Create a log-posterior function.

    Sums all log-density terms (log-likelihood and priors/hyperpriors) into
    an unnormalized log-posterior. Each term must have signature
    ``term(params) -> scalar`` where ``params`` is the merged
    ``fixed | infer | virtual`` dict.

    Parameters
    ----------
    model : Model
        Model used to build the merged parameter dict (fixed parameters and
        virtual parameter resolver). Required because every term consumes
        the merged dict.
    *logdensities : callable
        Variable number of log-density terms (typically a log-likelihood
        followed by priors and hyperpriors), each with signature
        ``logdensity(params) -> scalar``.

    Returns
    -------
    logposterior : callable
        JIT-compiled unnormalized log-posterior function with signature
        ``logposterior(infer_params, runtime_params=<snapshot>) -> scalar``.
        ``runtime_params`` is optional; the default is a snapshot of
        ``model.runtime_params`` taken at factory time. Pass explicitly to
        override.

    Examples
    --------
    >>> from epgf.model.likelihood import LogLikelihood
    >>> from epgf.inference.density import NormalLogDensity, LogGammaLogDensity
    >>>
    >>> loglikelihood = LogLikelihood(model, variate=data, surrogate='lognormal')
    >>> logdensity_beta = LogGammaLogDensity('log_beta', shape=2.0, scale=1.0)
    >>> logdensity_gamma = NormalLogDensity('gamma', mean=0.0, std=1.0)
    >>>
    >>> logposterior = LogPosterior(model, loglikelihood,
    ...                             logdensity_beta, logdensity_gamma)
    >>> lp = logposterior(infer_params)
    >>> grad_lp = jax.grad(logposterior)(infer_params)
    >>> lp_override = logposterior(infer_params, runtime_params={'scale': 2.0})
    """
    fixed_params = model.get_fixed_params()
    runtime_defaults = model.get_runtime_params()
    virtual_params_resolver = model.virtual_params_resolver

    def logposterior(infer_params, runtime_params=runtime_defaults):
        params = (
            fixed_params | infer_params | runtime_params
            | virtual_params_resolver(infer_params, runtime_params)
        )
        return jnp.sum(jnp.array([f(params) for f in logdensities]))

    return jax.jit(logposterior)
