"""
Log-density function factories for Bayesian inference.

The module provides function factories that create log-density functions
optimized with JAX for efficient automatic differentiation and JIT compilation.

Each factory takes a variate and distribution parameters. The variate is either
a ParamName (looked up in ``params`` at call time — typically an inferable
parameter, or a virtual parameter for derived quantities) or a fixed value
captured at factory time. Distribution parameters can likewise be a ParamName
(for hierarchical Bayesian modeling) or a fixed value.

Functions:
    NormalLogDensity: Factory for normal log-density
    LaplaceLogDensity: Factory for Laplace log-density
    LogGammaLogDensity: Factory for log-gamma log-density
    Matern3halfLogDensity: Factory for Matern 3/2 GP log-density
"""

from typing import Union, Any, TypeAlias
import jax
import jax.numpy as jnp
import jax.scipy.special

from ..model.base import ParamName

ParamInput: TypeAlias = Union[ParamName, Any]


def NormalLogDensity(variate: ParamInput, mean: ParamInput, std: ParamInput):
    """
    Factory for normal log-density.

    Parameters
    ----------
    variate : ParamInput
        Variate to evaluate. Either a ``ParamName`` looked up in ``params`` at
        call time, or a fixed value (scalar or array) captured at factory time.
    mean : ParamInput
        Mean parameter (ParamName or fixed value)
    std : ParamInput
        Standard deviation parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(params) -> scalar
    """
    variate_is_param = isinstance(variate, ParamName)
    mean_is_param = isinstance(mean, ParamName)
    std_is_param = isinstance(std, ParamName)

    def logdensity(params):
        x = params[variate] if variate_is_param else variate
        m = params[mean] if mean_is_param else mean
        s = params[std] if std_is_param else std
        return jnp.sum(-0.5 * jnp.log(2 * jnp.pi) - jnp.log(s) - 0.5 * ((x - m) / s)**2)

    return logdensity


def LaplaceLogDensity(variate: ParamInput, loc: ParamInput, scale: ParamInput):
    """
    Factory for Laplace log-density.

    Parameters
    ----------
    variate : ParamInput
        Variate to evaluate. Either a ``ParamName`` looked up in ``params`` at
        call time, or a fixed value (scalar or array) captured at factory time.
    loc : ParamInput
        Location parameter (ParamName or fixed value)
    scale : ParamInput
        Scale parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(params) -> scalar
    """
    variate_is_param = isinstance(variate, ParamName)
    loc_is_param = isinstance(loc, ParamName)
    scale_is_param = isinstance(scale, ParamName)

    def logdensity(params):
        x = params[variate] if variate_is_param else variate
        l = params[loc] if loc_is_param else loc
        s = params[scale] if scale_is_param else scale
        return jnp.sum(-jnp.log(2 * s) - jnp.abs(x - l) / s)

    return logdensity


def LogGammaLogDensity(variate: ParamInput, shape: ParamInput, scale: ParamInput):
    """
    Factory for log-gamma log-density.

    This represents a distribution for a log-transformed positive parameter.
    If X ~ Gamma(shape, scale), then Y = log(X) follows this distribution.

    Parameters
    ----------
    variate : ParamInput
        Variate to evaluate. Either a ``ParamName`` looked up in ``params`` at
        call time, or a fixed value (scalar or array) captured at factory time.
    shape : ParamInput
        Shape parameter (ParamName or fixed value, > 0)
    scale : ParamInput
        Scale parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(params) -> scalar
    """
    variate_is_param = isinstance(variate, ParamName)
    shape_is_param = isinstance(shape, ParamName)
    scale_is_param = isinstance(scale, ParamName)

    def logdensity(params):
        x = params[variate] if variate_is_param else variate
        sh = params[shape] if shape_is_param else shape
        sc = params[scale] if scale_is_param else scale
        return jnp.sum(-jax.scipy.special.gammaln(sh) - sh * jnp.log(sc) +
                       sh * x - jnp.exp(x) / sc)

    return logdensity


def Matern3halfLogDensity(variate: ParamInput, mean: ParamInput, length_scale: ParamInput,
                          magnitude: ParamInput, size: int):
    """
    Factory for Matern 3/2 Gaussian process log-density.

    The GP correlation structure is along the first axis of the variate (of
    length `size`). Trailing dimensions are treated as independent GPs. When
    `length_scale` and `magnitude` are scalar, a single kernel is shared across
    all trailing dimensions (optimized path). When they vary along trailing
    dimensions, each slice gets its own kernel via vmap.

    Parameters
    ----------
    variate : ParamInput
        Variate to evaluate. Either a ``ParamName`` looked up in ``params`` at
        call time, or a fixed value (array) captured at factory time. Array of
        shape ``(size,)`` or ``(size, ...)`` where trailing dimensions are
        independent GPs.
    mean : ParamInput
        Mean of the GP (ParamName or fixed value). Scalar or broadcastable
        to the variate shape.
    length_scale : ParamInput
        Length scale parameter (ParamName or fixed value, > 0). Scalar or
        broadcastable to the variate trailing dimensions.
    magnitude : ParamInput
        Signal standard deviation (ParamName or fixed value, > 0). Scalar or
        broadcastable to the variate trailing dimensions.
    size : int
        Number of points along the GP grid (first axis of variate).

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(params) -> scalar
    """
    variate_is_param = isinstance(variate, ParamName)
    mean_is_param = isinstance(mean, ParamName)
    length_scale_is_param = isinstance(length_scale, ParamName)
    magnitude_is_param = isinstance(magnitude, ParamName)

    # Precompute distance matrix (only depends on size)
    t = jnp.arange(size)
    tmat1, tmat2 = jnp.meshgrid(t, t)
    d = jnp.abs(tmat1 - tmat2)
    a = jnp.sqrt(3.)
    eye = jnp.eye(size)
    half_log_2pi = size * jnp.log(2 * jnp.pi) / 2

    def logdensity(params):
        x = params[variate] if variate_is_param else variate
        m = params[mean] if mean_is_param else mean
        ls = params[length_scale] if length_scale_is_param else length_scale
        mag = params[magnitude] if magnitude_is_param else magnitude

        v = (x - m).reshape(size, -1)
        n_other = v.shape[1]

        if jnp.ndim(ls) == 0 and jnp.ndim(mag) == 0:
            cov = mag**2 * (1 + a * d / ls) * jnp.exp(-a * d / ls) + 1e-6 * eye
            _, logdet = jnp.linalg.slogdet(cov)
            quad = jnp.sum(v * jnp.linalg.solve(cov, v))
            return -n_other * half_log_2pi - n_other * logdet / 2 - quad / 2
        else:
            ls_flat = jnp.broadcast_to(ls, x.shape[1:]).reshape(-1)
            mag_flat = jnp.broadcast_to(mag, x.shape[1:]).reshape(-1)

            def _single_gp(v_col, ls_i, mag_i):
                cov = mag_i**2 * (1 + a * d / ls_i) * jnp.exp(-a * d / ls_i) + 1e-6 * eye
                _, logdet = jnp.linalg.slogdet(cov)
                quad = jnp.dot(v_col, jnp.linalg.solve(cov, v_col))
                return -half_log_2pi - logdet / 2 - quad / 2

            return jnp.sum(jax.vmap(_single_gp)(v.T, ls_flat, mag_flat))

    return logdensity
