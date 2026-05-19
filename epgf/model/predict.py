"""
Prediction utilities for epidemiological models.

This module provides the Predict class for computing quantiles and
conditional predictions using surrogate distributions.
"""

from functools import partial

import jax
import jax.numpy as jnp
from .surrogate import (normal_quantile, lognormal_quantile,
                        normal_conditional_cumulants, lognormal_conditional_cumulants,
                        normal_sample, lognormal_sample)


def _bind_kwargs(fn, **kwargs):
    """Bind kwargs to function and append note to docstring."""
    if not kwargs:
        return fn
    bound = partial(fn, **kwargs)
    kwargs_str = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    bound.__doc__ = fn.__doc__ + f"\n\nNote\n----\nPre-configured with {kwargs_str}."
    return bound


class Predict:
    """
    Prediction class for computing quantiles and conditional distributions.

    Provides methods to compute quantiles and conditional cumulants
    using either normal or lognormal surrogate distributions.

    Parameters
    ----------
    model : EpiModel
        The epidemiological model instance
    surrogate : str, default='normal'
        Surrogate distribution ('normal' or 'lognormal')
    surrogate_kwargs : dict, optional
        Additional kwargs for surrogate functions (e.g., {'translation': -0.5})

    Examples
    --------
    >>> predict = Predict(model, surrogate='lognormal')
    >>> result = predict.quantile(q=[0.05, 0.5, 0.95], infer_params=params)
    >>> cond_mean, cond_cov = predict.conditional_cumulants(infer_params=params, data=obs)
    """

    def __init__(self, model, surrogate='normal', surrogate_kwargs=None):
        # Capture model methods at creation time
        self.mean_fn = model.mean
        self.cov_fn = model.cov
        self.infer_params_defaults = model.get_infer_params_defaults()
        self.runtime_params_defaults = model.get_runtime_params()

        # Store surrogate type
        self.surrogate = surrogate
        kwargs = surrogate_kwargs if surrogate_kwargs is not None else {}

        # Select and bind appropriate functions based on surrogate type
        if surrogate == 'normal':
            self.quantile_fn = normal_quantile
            self.cond_cumulants_fn = normal_conditional_cumulants
            self.sample_fn = normal_sample
        elif surrogate == 'lognormal':
            self.quantile_fn = _bind_kwargs(lognormal_quantile, **kwargs)
            self.cond_cumulants_fn = _bind_kwargs(lognormal_conditional_cumulants, **kwargs)
            self.sample_fn = _bind_kwargs(lognormal_sample, **kwargs)
        else:
            raise ValueError(f"Unknown surrogate: {surrogate}")

    def conditional_cumulants(self, infer_params=None, data=None, runtime_params=None):
        """
        Compute conditional or unconditional mean and covariance.

        Parameters
        ----------
        infer_params : dict, optional
            Inferable parameter values. If None, uses model defaults
        data : array, optional
            First k observed values. If None, returns unconditional distribution
        runtime_params : dict, optional
            Runtime parameter overrides. If None, uses model defaults captured
            at Predict construction time.

        Returns
        -------
        mean : array
            Conditional mean if data provided, otherwise unconditional mean
        cov : array
            Conditional covariance if data provided, otherwise unconditional covariance

        Examples
        --------
        >>> # Unconditional
        >>> mean, cov = predict.conditional_cumulants()
        >>> # Conditional on first 3 observations
        >>> cond_mean, cond_cov = predict.conditional_cumulants(data=obs[:3])
        """
        if infer_params is None:
            infer_params = self.infer_params_defaults
        if runtime_params is None:
            runtime_params = self.runtime_params_defaults

        mean = self.mean_fn(infer_params, runtime_params)
        cov = self.cov_fn(infer_params, runtime_params)

        if data is None:
            return mean, cov
        else:
            return self.cond_cumulants_fn(mean, cov, data)

    def quantile(self, q=[0.05, 0.25, 0.5, 0.75, 0.95], infer_params=None, data=None, runtime_params=None):
        """
        Compute predictive quantile values.

        Parameters
        ----------
        q : list, default=[0.05, 0.25, 0.5, 0.75, 0.95]
            Quantile values in [0, 1]
        infer_params : dict, optional
            Inferable parameter values. If None, uses model defaults
        data : array, optional
            First k observed values. If None, computes unconditional quantiles

        Returns
        -------
        array
            Shape (len(q), n) for unconditional case
            Shape (len(q), n-k) for conditional case with k observations

        Examples
        --------
        >>> # Unconditional 95% credible interval
        >>> result = predict.quantile(q=[0.025, 0.975])
        >>> # Conditional quantiles given first 5 observations
        >>> cond_result = predict.quantile(data=obs[:5])
        """
        mean, cov = self.conditional_cumulants(infer_params, data, runtime_params)
        return self.quantile_fn(q, mean, cov)

    def sample(self, num_samples, *, seed=None, key=None, infer_params=None, data=None, runtime_params=None):
        """
        Generate samples from the predictive distribution.

        Parameters
        ----------
        num_samples : int
            Number of samples to generate
        seed : int, optional
            Seed for random number generator. Mutually exclusive with `key`.
        key : jax.Array, optional
            PRNG key (e.g., from jax.random.key or jax.random.split).
            Mutually exclusive with `seed`.
        infer_params : dict, optional
            Inferable parameter values. If None, uses model defaults
        data : array, optional
            First k observed values. If None, samples from unconditional distribution

        Returns
        -------
        samples : array
            Shape (num_samples, n) for unconditional case
            Shape (num_samples, n-k) for conditional case with k observations

        Examples
        --------
        >>> # Unconditional samples with an integer seed
        >>> samples = predict.sample(num_samples=1000, seed=42)
        >>> # Using an explicit JAX PRNG key (e.g., for chained keys)
        >>> import jax
        >>> key = jax.random.key(0)
        >>> k1, k2 = jax.random.split(key)
        >>> samples = predict.sample(num_samples=1000, key=k1)
        >>> # Conditional samples given first 5 observations
        >>> cond_samples = predict.sample(num_samples=1000, key=k2, data=obs[:5])
        """
        if (seed is None) == (key is None):
            raise ValueError("Provide exactly one of `seed` or `key`.")
        if seed is not None:
            key = jax.random.key(seed)

        mean, cov = self.conditional_cumulants(infer_params, data, runtime_params)
        return self.sample_fn(mean, cov, key, num_samples)
