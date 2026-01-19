"""
Log-density function factories for Bayesian inference.

The module provides function factories that create log-density functions
optimized with JAX for efficient automatic differentiation and JIT compilation.

Each factory takes a variate (ParamName) and distribution parameters. The variate
must be defined in the model via add_param with param_type='infer'. Distribution
parameters can either be ParamName and inferred as well (for hierarchical Bayesian
modeling) or fixed values.

Functions:
    NormalLogDensity: Factory for normal log-density
    LaplaceLogDensity: Factory for Laplace log-density
    LogGammaLogDensity: Factory for log-gamma log-density
    Matern3halfLogDensity: Factory for Matern 3/2 GP log-density
"""

from typing import Union, Any, TypeAlias
import jax.numpy as jnp
import jax.scipy.special

from ..model.base import ParamName

ParamInput: TypeAlias = Union[ParamName, Any]


def NormalLogDensity(variate: ParamName, mean: ParamInput, std: ParamInput):
    """
    Factory for normal log-density.

    Parameters
    ----------
    variate : ParamName
        Name of the variate in infer_params
    mean : ParamInput
        Mean parameter (ParamName or fixed value)
    std : ParamInput
        Standard deviation parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(infer_params) -> scalar
    """
    mean_is_param = isinstance(mean, ParamName)
    std_is_param = isinstance(std, ParamName)

    def logdensity(infer_params):
        x = infer_params[variate]
        m = infer_params[mean] if mean_is_param else mean
        s = infer_params[std] if std_is_param else std
        return jnp.sum(-0.5 * jnp.log(2 * jnp.pi) - jnp.log(s) - 0.5 * ((x - m) / s)**2)

    return logdensity


def LaplaceLogDensity(variate: ParamName, loc: ParamInput, scale: ParamInput):
    """
    Factory for Laplace log-density.

    Parameters
    ----------
    variate : ParamName
        Name of the variate in infer_params
    loc : ParamInput
        Location parameter (ParamName or fixed value)
    scale : ParamInput
        Scale parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(infer_params) -> scalar
    """
    loc_is_param = isinstance(loc, ParamName)
    scale_is_param = isinstance(scale, ParamName)

    def logdensity(infer_params):
        x = infer_params[variate]
        l = infer_params[loc] if loc_is_param else loc
        s = infer_params[scale] if scale_is_param else scale
        return jnp.sum(-jnp.log(2 * s) - jnp.abs(x - l) / s)

    return logdensity


def LogGammaLogDensity(variate: ParamName, shape: ParamInput, scale: ParamInput):
    """
    Factory for log-gamma log-density.

    This represents a distribution for a log-transformed positive parameter.
    If X ~ Gamma(shape, scale), then Y = log(X) follows this distribution.

    Parameters
    ----------
    variate : ParamName
        Name of the variate in infer_params
    shape : ParamInput
        Shape parameter (ParamName or fixed value, > 0)
    scale : ParamInput
        Scale parameter (ParamName or fixed value, > 0)

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(infer_params) -> scalar
    """
    shape_is_param = isinstance(shape, ParamName)
    scale_is_param = isinstance(scale, ParamName)

    def logdensity(infer_params):
        x = infer_params[variate]
        sh = infer_params[shape] if shape_is_param else shape
        sc = infer_params[scale] if scale_is_param else scale
        return jnp.sum(-jax.scipy.special.gammaln(sh) - sh * jnp.log(sc) +
                       sh * x - jnp.exp(x) / sc)

    return logdensity


def Matern3halfLogDensity(variate: ParamName, mean: ParamInput, length_scale: ParamInput,
                          magnitude: ParamInput, size: int):
    """
    Factory for Matern 3/2 Gaussian process log-density.

    Parameters
    ----------
    variate : ParamName
        Name of the variate in infer_params. Should be an array of length `size`.
    mean : ParamInput
        Mean of the GP (ParamName or fixed value). Scalar or array of length `size`.
    length_scale : ParamInput
        Length scale parameter (ParamName or fixed value, > 0)
    magnitude : ParamInput
        Signal standard deviation (ParamName or fixed value, > 0)
    size : int
        Number of points for the grid

    Returns
    -------
    logdensity : callable
        Function with signature logdensity(infer_params) -> scalar
    """
    mean_is_param = isinstance(mean, ParamName)
    length_scale_is_param = isinstance(length_scale, ParamName)
    magnitude_is_param = isinstance(magnitude, ParamName)

    # Precompute distance matrix (only depends on size)
    t = jnp.arange(size)
    tmat1, tmat2 = jnp.meshgrid(t, t)
    d = jnp.abs(tmat1 - tmat2)
    a = jnp.sqrt(3.)
    eye = jnp.eye(size)
    norm_const = -size * jnp.log(2 * jnp.pi) / 2

    def logdensity(infer_params):
        x = infer_params[variate]
        m = infer_params[mean] if mean_is_param else mean
        ls = infer_params[length_scale] if length_scale_is_param else length_scale
        mag = infer_params[magnitude] if magnitude_is_param else magnitude

        cov = mag**2 * (1 + a * d / ls) * jnp.exp(-a * d / ls)
        cov = cov + 1e-6 * eye

        mean_vec = jnp.zeros(size) + m
        _, logdet = jnp.linalg.slogdet(cov)

        v = x - mean_vec
        return norm_const - logdet / 2 - jnp.dot(v, jnp.linalg.solve(cov, v)) / 2

    return logdensity
