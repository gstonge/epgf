import jax

from .base import ParamName
from .surrogate import normal_loglikelihood, lognormal_loglikelihood


def LogLikelihood(model, variate, surrogate='normal', surrogate_kwargs=None):
    """
    Create a log-likelihood function.

    Parameters
    ----------
    model : EpiModel
        The epidemiological model instance.
    variate : ParamName or array-like
        Observed data fed to the surrogate likelihood. Either a fixed array
        captured at factory time, or a ``ParamName`` looked up in the merged
        ``fixed | infer | virtual`` params dict at call time (useful when an
        inferable parameter or a virtual parameter feeds the data slot).
    surrogate : str, default='normal'
        Surrogate distribution ('normal' or 'lognormal').
    surrogate_kwargs : dict, optional
        Additional kwargs for the surrogate likelihood, e.g.
        ``{'translation': -0.5}`` for lognormal.

    Returns
    -------
    loglikelihood : callable
        JIT-compiled ``loglikelihood(params) -> scalar`` where ``params`` is
        the merged params dict. Same calling convention as the density
        factories. Gradients flow through standard reverse-mode AD.

    Examples
    --------
    >>> loglikelihood = LogLikelihood(model, variate=data, surrogate='normal')
    >>> ll = loglikelihood(params)  # params = fixed | infer | virtual
    """
    surrogate_kwargs = surrogate_kwargs or {}

    if surrogate == 'normal':
        ll_fn = normal_loglikelihood
    elif surrogate == 'lognormal':
        ll_fn = lognormal_loglikelihood
    else:
        raise ValueError(f"Unknown surrogate: {surrogate!r}")

    mean_fn = model.mean
    cov_fn = model.cov
    infer_keys = tuple(model.infer_params_defaults)
    runtime_keys = tuple(model.runtime_params)
    variate_is_param = isinstance(variate, ParamName)

    def loglikelihood(params):
        # Pass infer- and runtime-only to mean/cov so their internal virtual
        # resolver doesn't re-evaluate virtuals against an input dict that
        # already contains them (matters when there are array-valued virtuals).
        infer = {k: params[k] for k in infer_keys}
        runtime = {k: params[k] for k in runtime_keys}
        mean = mean_fn(infer, runtime)
        cov = cov_fn(infer, runtime)
        d = params[variate] if variate_is_param else variate
        return ll_fn(mean, cov, d, **surrogate_kwargs)

    return jax.jit(loglikelihood)
