import jax
import jax.numpy as jnp
from .surrogate import (normal_loglikelihood, normal_grad_loglikelihood,
                        lognormal_loglikelihood, lognormal_grad_loglikelihood)


def LogLikelihood(model, surrogate='normal', surrogate_kwargs=None):
    """
    Create a log-likelihood function with custom gradient.

    Parameters
    ----------
    model : EpiModel
        The epidemiological model instance
    surrogate : str, default='normal'
        Surrogate distribution for likelihood ('normal' or 'lognormal')
    surrogate_kwargs : dict, optional
        Additional keyword arguments for surrogate likelihood functions
        (e.g., {'translation': -0.5} for lognormal)

    Returns
    -------
    loglikelihood : callable
        JIT-compiled function with signature loglikelihood(infer_params, data) -> scalar
        Uses custom VJP for efficient gradient computation

    Examples
    --------
    >>> loglikelihood = LogLikelihood(model, surrogate='normal')
    >>> ll = loglikelihood(infer_params, data)
    >>> grad_ll = jax.grad(loglikelihood)(infer_params, data)
    """
    if surrogate_kwargs is None:
        surrogate_kwargs = {}

    # Capture model functions at creation time
    mean_fn = model.mean
    cov_fn = model.cov
    dmean_fn = model.dmean
    dcov_fn = model.dcov

    # Select surrogate functions
    if surrogate == 'normal':
        ll_fn = normal_loglikelihood
        grad_ll_fn = normal_grad_loglikelihood
    elif surrogate == 'lognormal':
        ll_fn = lognormal_loglikelihood
        grad_ll_fn = lognormal_grad_loglikelihood
    else:
        raise ValueError(f"Unknown surrogate: {surrogate}")

    @jax.custom_vjp
    def loglikelihood(infer_params, data):
        mean = mean_fn(infer_params)
        cov = cov_fn(infer_params)
        return ll_fn(mean, cov, data, **surrogate_kwargs)

    def loglikelihood_fwd(infer_params, data):
        mean = mean_fn(infer_params)
        cov = cov_fn(infer_params)
        dmean = dmean_fn(infer_params)
        dcov = dcov_fn(infer_params)
        ll = ll_fn(mean, cov, data, **surrogate_kwargs)
        aux = (mean, dmean, cov, dcov, data)
        return ll, aux

    def loglikelihood_bwd(aux, g):
        mean, dmean, cov, dcov, data = aux
        grad_params = grad_ll_fn(mean, dmean, cov, dcov, data, **surrogate_kwargs)
        return (jax.tree.map(lambda x: g * x, grad_params), None)

    loglikelihood.defvjp(loglikelihood_fwd, loglikelihood_bwd)

    return jax.jit(loglikelihood)
