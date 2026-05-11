import jax
import jax.numpy as jnp
from .surrogate import (normal_loglikelihood, _normal_loglikelihood_gradients,
                        lognormal_loglikelihood, _lognormal_loglikelihood_gradients)


def LogLikelihood(model, surrogate='normal', surrogate_kwargs=None):
    """
    Create a log-likelihood function with custom gradient.

    Uses a custom VJP that avoids materializing the full Jacobian tensors
    dmean and dcov. Instead, the backward pass computes the gradient via
    reverse-mode AD through the cumulant functions, contracting with the
    surrogate likelihood gradients on the fly.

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

    # Select surrogate functions
    if surrogate == 'normal':
        ll_fn = normal_loglikelihood
        surrogate_grad_fn = _normal_loglikelihood_gradients
    elif surrogate == 'lognormal':
        ll_fn = lognormal_loglikelihood
        surrogate_grad_fn = lambda m, c, d: _lognormal_loglikelihood_gradients(
            mean=m, cov=c, data=d, **surrogate_kwargs
        )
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
        ll = ll_fn(mean, cov, data, **surrogate_kwargs)
        return ll, (infer_params, mean, cov, data)

    def loglikelihood_bwd(aux, g):
        infer_params, mean, cov, data = aux
        dl_dmean, dl_dcov, dl_ddata = surrogate_grad_fn(mean, cov, data)

        def scalar_objective(theta):
            m = mean_fn(theta)
            c = cov_fn(theta)
            return jnp.dot(dl_dmean, m) + jnp.sum(dl_dcov * c)

        grad_params = jax.grad(scalar_objective)(infer_params)
        return (jax.tree.map(lambda x: g * x, grad_params), g * dl_ddata)

    loglikelihood.defvjp(loglikelihood_fwd, loglikelihood_bwd)

    return jax.jit(loglikelihood)
