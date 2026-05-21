"""
Surrogate likelihood functions for epidemiological models.

This module provides multivariate normal and lognormal surrogate likelihoods
with their analytical gradients for Bayesian inference.
"""

import warnings

import jax
import jax.numpy as jnp
import jax.random as random
from jax.scipy.linalg import solve_triangular
from jax.scipy.stats import norm


_DEPRECATION_MSG = (
    "{name} is deprecated. Surrogate-likelihood gradients are no longer "
    "needed: LogLikelihood now relies on JAX reverse-mode autodiff through "
    "the model's cumulant functions. This function will be removed in a "
    "future release."
)


def _warn_deprecated(name):
    warnings.warn(
        _DEPRECATION_MSG.format(name=name),
        DeprecationWarning,
        stacklevel=3,
    )


def extract_lognormal_params(mean, cov, translation=-10):
    """
    Extract lognormal distribution parameters via moment matching.

    Parameters
    ----------
    mean : float or array
        Target mean. Scalar for univariate, 1D array for multivariate.
    cov : float or array
        For univariate: variance (scalar).
        For multivariate: variances (1D array) or covariance matrix (2D array).
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    params : dict
        Dictionary containing:
        - shifted_mean : same shape as mean
        - target_var : scalar or 1D array (diagonal of cov for 2D input)
        - log_space_var : same shape as target_var
        - log_space_std : same shape as target_var
        - log_space_mean : same shape as mean
        - log_space_cov : 2D array (only present for 2D cov input)
        - scaling_factor : 2D array (only present for 2D cov input)
        - dim : int
    """
    shifted_mean = mean - translation

    if jnp.ndim(cov) == 2:
        target_var = jnp.diag(cov)
    else:
        target_var = cov

    dim = 1 if jnp.ndim(mean) == 0 else mean.shape[0]

    log_space_var = jnp.log1p(target_var / shifted_mean**2)
    log_space_std = jnp.sqrt(log_space_var)
    log_space_mean = jnp.log(shifted_mean) - log_space_var / 2

    result = {
        'shifted_mean': shifted_mean,
        'target_var': target_var,
        'log_space_var': log_space_var,
        'log_space_std': log_space_std,
        'log_space_mean': log_space_mean,
        'dim': dim
    }

    # Compute full covariance structure only for 2D cov input
    if jnp.ndim(cov) == 2:
        mean_sum = log_space_mean[:, None] + log_space_mean[None, :]
        var_sum = log_space_var[:, None] + log_space_var[None, :]
        scaling_factor = jnp.exp(mean_sum + var_sum / 2)

        std_product = log_space_std[:, None] * log_space_std[None, :]
        log_space_corr = jnp.log1p(cov / scaling_factor) / std_product

        log_space_cov = jnp.diag(log_space_std) @ log_space_corr @ jnp.diag(log_space_std)

        result['log_space_cov'] = log_space_cov
        result['scaling_factor'] = scaling_factor

    return result


def lognormal_sample(mean, cov, key, num_samples, translation=-10):
    """
    Sample from a translated multivariate lognormal distribution.

    Samples are generated via moment matching: the function extracts parameters
    of the underlying normal distribution, samples from it, and transforms to
    lognormal space.

    Parameters
    ----------
    mean : array
        Target mean vector (shape: (dim,))
    cov : array
        Target covariance matrix (shape: (dim, dim))
    key : jax.Array
        PRNG key (e.g., from jax.random.key or jax.random.split)
    num_samples : int
        Number of samples to generate
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    samples : array
        Array of shape (num_samples, dim) containing samples from the
        translated lognormal distribution

    Notes
    -----
    If the computed log-space covariance is not positive definite, sampling
    will fail. This can occur if the moment matching problem is ill-conditioned.

    Examples
    --------
    >>> mean = model.mean(infer_params)
    >>> cov = model.cov(infer_params)
    >>> samples = lognormal_sample(mean, cov, jax.random.key(42), num_samples=1000)
    """
    # Extract underlying normal distribution parameters via moment matching
    params = extract_lognormal_params(mean, cov, translation)
    mu = params['log_space_mean']
    sigma = params['log_space_cov']

    # Sample from underlying normal distribution
    normal_samples = random.multivariate_normal(key, mu, sigma, shape=(num_samples,))

    # Transform to lognormal: Y = exp(X) + translation
    lognormal_samples = jnp.exp(normal_samples) + translation

    return lognormal_samples


def normal_sample(mean, cov, key, num_samples):
    """
    Sample from a multivariate normal distribution.

    Parameters
    ----------
    mean : array
        Mean vector (shape: (dim,))
    cov : array
        Covariance matrix (shape: (dim, dim))
    key : jax.Array
        PRNG key (e.g., from jax.random.key or jax.random.split)
    num_samples : int
        Number of samples to generate

    Returns
    -------
    samples : array
        Array of shape (num_samples, dim) containing samples from the
        multivariate normal distribution

    Examples
    --------
    >>> mean = model.mean(infer_params)
    >>> cov = model.cov(infer_params)
    >>> samples = normal_sample(mean, cov, jax.random.key(42), num_samples=1000)
    """
    samples = random.multivariate_normal(key, mean, cov, shape=(num_samples,))
    return samples


#=============================
# Likelihood evaluation
#=============================

def _normal_loglikelihood_gradients(mean, cov, data):
    """
    Compute gradient vectors/matrices for multivariate normal log-likelihood.
    Helper function that computes gradients w.r.t. mean, covariance, and data.

    .. deprecated::
        Surrogate-likelihood gradients are no longer needed: ``LogLikelihood``
        now relies on JAX reverse-mode autodiff through the model's cumulant
        functions. This function will be removed in a future release.

    Parameters
    ----------
    mean : array
        Mean vector
    cov : array
        Covariance matrix
    data : array
        Observed data vector

    Returns
    -------
    grad_wrt_mean : array
        Gradient w.r.t. mean vector (cov_inv @ (data - mean))
    grad_wrt_cov : array
        Gradient w.r.t. covariance matrix
    grad_wrt_data : array
        Gradient w.r.t. data vector (-cov_inv @ (data - mean))
    """
    _warn_deprecated('_normal_loglikelihood_gradients')
    cov_inv = jnp.linalg.inv(cov)
    v = data - mean
    cov_inv_v = cov_inv @ v
    grad_wrt_cov = -0.5 * cov_inv + 0.5 * (cov_inv @ jnp.outer(v, v) @ cov_inv)
    grad_wrt_data = -cov_inv_v
    return cov_inv_v, grad_wrt_cov, grad_wrt_data


def _lognormal_loglikelihood_gradients(mean, cov, data, translation=-10):
    """
    Compute gradient vectors/matrices for lognormal log-likelihood.
    Helper function that computes gradients w.r.t. target mean, covariance,
    and data, before any chain rule with model parameters.

    .. deprecated::
        Surrogate-likelihood gradients are no longer needed: ``LogLikelihood``
        now relies on JAX reverse-mode autodiff through the model's cumulant
        functions. This function will be removed in a future release.

    Parameters
    ----------
    mean : array
        Target mean vector
    cov : array
        Target covariance matrix
    data : array
        Observed data vector
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    grad_wrt_mean : array
        Gradient w.r.t. mean vector, shape (n_obs,)
    grad_wrt_cov : array
        Gradient w.r.t. covariance matrix, shape (n_obs, n_obs)
    grad_wrt_data : array
        Gradient w.r.t. data vector, shape (n_obs,)
    """
    _warn_deprecated('_lognormal_loglikelihood_gradients')
    grad_wrt_mean, grad_wrt_cov, grad_wrt_data = jax.grad(
        lognormal_loglikelihood, argnums=(0, 1, 2)
    )(mean, cov, data, translation)
    return grad_wrt_mean, grad_wrt_cov, grad_wrt_data


def _normal_loglikelihood_cholesky(mean, cov, data):
    """Value via one Cholesky; -inf when cov is not positive definite."""
    dim = mean.shape[0]
    L = jnp.linalg.cholesky(cov)
    v = data - mean
    z = solve_triangular(L, v, lower=True)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    ll = -dim * jnp.log(2 * jnp.pi) / 2 - logdet / 2 - jnp.dot(z, z) / 2
    return jnp.where(jnp.isnan(ll), -jnp.inf, ll)


def _normal_loglikelihood_slogdet(mean, cov, data):
    """Equivalent value via slogdet + solve; autodiffed for the backward pass."""
    dim = mean.shape[0]
    _, logdet = jnp.linalg.slogdet(cov)
    v = data - mean
    cov_inv_v = jnp.linalg.solve(cov, v)
    return -dim * jnp.log(2 * jnp.pi) / 2 - logdet / 2 - jnp.dot(v, cov_inv_v) / 2


@jax.custom_vjp
def normal_loglikelihood(mean, cov, data):
    """
    Compute log-likelihood for multivariate normal distribution.

    Parameters
    ----------
    mean : array
        Mean vector
    cov : array
        Covariance matrix
    data : array
        Observed data vector

    Returns
    -------
    float
        Log-likelihood value, or ``-inf`` if ``cov`` is not positive definite.

    Notes
    -----
    Value uses a Cholesky factorization (and flags a non-PD covariance);
    gradient is autodiff of the equivalent slogdet + solve form.
    """
    return _normal_loglikelihood_cholesky(mean, cov, data)


def _normal_loglikelihood_fwd(mean, cov, data):
    return _normal_loglikelihood_cholesky(mean, cov, data), (mean, cov, data)


def _normal_loglikelihood_bwd(residuals, g):
    return jax.vjp(_normal_loglikelihood_slogdet, *residuals)[1](g)


normal_loglikelihood.defvjp(_normal_loglikelihood_fwd, _normal_loglikelihood_bwd)


def normal_grad_loglikelihood(mean, dmean, cov, dcov, data):
    """
    Compute analytical gradient of normal log-likelihood.

    .. deprecated::
        Surrogate-likelihood gradients are no longer needed: ``LogLikelihood``
        now relies on JAX reverse-mode autodiff through the model's cumulant
        functions. This function will be removed in a future release.

    Parameters
    ----------
    mean : array
        Mean vector
    dmean : dict
        Jacobian of mean w.r.t. parameters
    cov : array
        Covariance matrix
    dcov : dict
        Jacobian of covariance w.r.t. parameters
    data : array
        Observed data vector

    Returns
    -------
    gradient : dict
        Gradient dict with same structure as dmean/dcov
    """
    _warn_deprecated('normal_grad_loglikelihood')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        grad_wrt_mean, grad_wrt_cov, _ = _normal_loglikelihood_gradients(mean, cov, data)

    # Chain with parameter Jacobians
    grad_mean_dict = jax.tree.map(lambda dm: jnp.einsum('i,i...->...', grad_wrt_mean, dm), dmean)
    # For covariance: contract over matrix dimensions, keep parameter dimensions
    grad_cov_dict = jax.tree.map(lambda dc: jnp.einsum('ij,ij...->...', grad_wrt_cov, dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient


def lognormal_loglikelihood(mean, cov, data, translation=-10):
    """
    Compute log-likelihood for translated multivariate lognormal distribution.

    Parameters are obtained via moment matching to model mean and covariance.

    Parameters
    ----------
    mean : array
        Target mean vector
    cov : array
        Target covariance matrix
    data : array
        Observed count data vector
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    float
        Log-likelihood value

    Notes
    -----
    Returns ``-inf`` if the moment-matched log-space covariance is not
    positive definite.
    """
    params = extract_lognormal_params(mean, cov, translation)

    log_space_mean = params['log_space_mean']
    log_space_cov = params['log_space_cov']

    # Transform data to log-space
    transformed_data = jnp.log(data - translation)

    # Evaluate MVN log-likelihood in transformed space (reuse normal_loglikelihood)
    gaussian_ll = normal_loglikelihood(log_space_mean, log_space_cov, transformed_data)

    # Jacobian correction for transformation
    jacobian_term = -jnp.sum(jnp.log(data - translation))

    return gaussian_ll + jacobian_term


def lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation=-10):
    """
    Compute analytical gradient of lognormal log-likelihood.

    .. deprecated::
        Surrogate-likelihood gradients are no longer needed: ``LogLikelihood``
        now relies on JAX reverse-mode autodiff through the model's cumulant
        functions. This function will be removed in a future release.

    Parameters
    ----------
    mean : array
        Target mean vector
    dmean : dict
        Jacobian of mean w.r.t. parameters
    cov : array
        Target covariance matrix
    dcov : dict
        Jacobian of covariance w.r.t. parameters
    data : array
        Observed data vector
    translation : float, optional
        Translation parameter. Default: -10

    Returns
    -------
    gradient : dict
        Gradient dict with same structure as dmean/dcov
    """
    _warn_deprecated('lognormal_grad_loglikelihood')
    # Use JAX autodiff to get gradients of log-space parameters w.r.t. mean and cov
    def get_log_space_params(mean, cov):
        params = extract_lognormal_params(mean, cov, translation)
        return params['log_space_mean'], params['log_space_cov']

    log_space_mean, log_space_cov = get_log_space_params(mean, cov)

    # Compute gradients of log-likelihood w.r.t. log-space parameters
    transformed_data = jnp.log(data - translation)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        grad_wrt_log_mean, grad_wrt_log_cov, _ = _normal_loglikelihood_gradients(
            log_space_mean, log_space_cov, transformed_data
        )

    # Use JAX to compute Jacobians of log-space params w.r.t. mean and cov
    # grad_mean shape: (dim,) w.r.t. mean
    # grad_cov shape: (dim, dim) w.r.t. cov
    grad_mean_wrt_mean, grad_mean_wrt_cov = jax.grad(lambda m, c: jnp.sum(grad_wrt_log_mean * get_log_space_params(m, c)[0]), argnums=(0, 1))(mean, cov)
    grad_cov_wrt_mean, grad_cov_wrt_cov = jax.grad(lambda m, c: jnp.sum(grad_wrt_log_cov * get_log_space_params(m, c)[1]), argnums=(0, 1))(mean, cov)
    # Total gradients w.r.t. mean and cov
    grad_target_mean = grad_mean_wrt_mean + grad_cov_wrt_mean
    grad_target_cov = grad_mean_wrt_cov + grad_cov_wrt_cov

    # Chain with parameter Jacobians
    grad_mean_dict = jax.tree.map(lambda dm: jnp.einsum('i,i...->...', grad_target_mean, dm), dmean)
    grad_cov_dict = jax.tree.map(lambda dc: jnp.einsum('ij,ij...->...', grad_target_cov, dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient


#===========================
# Quantiles
#===========================

def normal_quantile(q, mean, cov):
    """
    Compute quantiles for normal distribution marginals.

    Parameters
    ----------
    q : float or array_like
        Quantile values in [0, 1]
    mean : float or array
        Mean parameter. Scalar for univariate, 1D array for multivariate.
    cov : float or array
        For univariate: variance (scalar).
        For multivariate: variances (1D array) or covariance matrix (2D array).

    Returns
    -------
    quantiles : array
        Quantile values. Shape depends on inputs:
        - q scalar, mean scalar → scalar
        - q array (n,), mean scalar → array (n,)
        - q scalar, mean array (m,) → array (m,)
        - q array (n,), mean array (m,) → array (n, m)

    Notes
    -----
    Computes marginal quantiles only; correlations in covariance matrix are ignored.
    """
    if jnp.ndim(cov) == 2:
        std = jnp.sqrt(jnp.diag(cov))
    else:
        std = jnp.sqrt(cov)

    z = norm.ppf(jnp.asarray(q))
    if jnp.ndim(z) > 0 and jnp.ndim(mean) > 0:
        z = z[:, None]
    return mean + std * z


def lognormal_quantile(q, mean, cov, translation=-10):
    """
    Compute quantiles for translated lognormal distribution marginals.

    Parameters
    ----------
    q : float or array_like
        Quantile values in [0, 1]
    mean : float or array
        Target mean. Scalar for univariate, 1D array for multivariate.
    cov : float or array
        For univariate: variance (scalar).
        For multivariate: variances (1D array) or covariance matrix (2D array).
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    quantiles : array
        Quantile values. Shape depends on inputs:
        - q scalar, mean scalar → scalar
        - q array (n,), mean scalar → array (n,)
        - q scalar, mean array (m,) → array (m,)
        - q array (n,), mean array (m,) → array (n, m)

    Notes
    -----
    Computes marginal quantiles only; correlations in covariance matrix are ignored.
    Uses moment matching via extract_lognormal_params internally.
    """
    params = extract_lognormal_params(mean, cov, translation)
    log_space_mean = params['log_space_mean']
    log_space_std = params['log_space_std']

    z = norm.ppf(jnp.asarray(q))
    if jnp.ndim(z) > 0 and jnp.ndim(mean) > 0:
        z = z[:, None]
    return translation + jnp.exp(log_space_mean + log_space_std * z)

#===========================
# Conditional cumulants
#===========================

def normal_conditional_cumulants(mean, cov, data):
    """
    Compute conditional distribution parameters for multivariate normal.

    Given a multivariate normal distribution over n variables, computes the
    conditional distribution of the last (n - k) unobserved variables given
    observed values for the first k variables.

    The conditioning uses standard Gaussian formulas:
        μ₂|₁ = μ₂ + Σ₂₁ Σ₁₁⁻¹ (x₁ - μ₁)
        Σ₂|₁ = Σ₂₂ - Σ₂₁ Σ₁₁⁻¹ Σ₁₂

    where subscript 1 denotes the first k (observed) variables and
    subscript 2 denotes the last (n-k) unobserved variables.

    Parameters
    ----------
    mean : array
        Mean vector of the full distribution, shape (n,)
    cov : array
        Covariance matrix of the full distribution, shape (n, n)
    data : array
        Observed values for the first k variables, shape (k,) where k < n

    Returns
    -------
    cond_mean : array
        Conditional mean, shape (n-k,)
    cond_cov : array
        Conditional covariance, shape (n-k, n-k)

    Raises
    ------
    ValueError
        If data length is invalid (empty, or >= length of mean)
    """
    n = len(mean)
    k = len(data)
    M = n - k

    if k <= 0:
        raise ValueError(f"data must contain at least 1 observation, got {k}")
    if k >= n:
        raise ValueError(f"data length ({k}) must be less than mean length ({n})")
    if cov.shape != (n, n):
        raise ValueError(f"cov shape {cov.shape} inconsistent with mean length {n}")

    cond_mean = mean[-M:] + cov[-M:,:-M] @ jnp.linalg.inv(cov[:-M,:-M]) @ (data - mean[:-M])
    cond_cov = cov[-M:,-M:] - cov[-M:,:-M] @ jnp.linalg.inv(cov[:-M,:-M]) @ cov[:-M,-M:]
    return cond_mean, cond_cov


def lognormal_conditional_cumulants(mean, cov, data, translation=-10):
    """
    Compute conditional distribution parameters for multivariate lognormal.

    Given a multivariate lognormal distribution over n variables, computes the
    conditional distribution of the last (n - k) unobserved variables given
    observed values for the first k variables.

    The method transforms to log-space, applies Gaussian conditioning formulas,
    and transforms the conditional parameters back to the original scale.

    Parameters
    ----------
    mean : array
        Mean vector of the full distribution, shape (n,)
    cov : array
        Covariance matrix of the full distribution, shape (n, n)
    data : array
        Observed values for the first k variables, shape (k,) where k < n
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -10

    Returns
    -------
    cond_mean : array
        Conditional mean, shape (n-k,)
    cond_cov : array
        Conditional covariance, shape (n-k, n-k)

    Raises
    ------
    ValueError
        If data length is invalid (delegated to normal_conditional_cumulants)
    """
    params = extract_lognormal_params(mean, cov, translation)
    log_space_mean = params['log_space_mean']
    log_space_cov = params['log_space_cov']

    transformed_data = jnp.log(data - translation)

    cond_log_space_mean, cond_log_space_cov = normal_conditional_cumulants(
        log_space_mean, log_space_cov, transformed_data
    )

    cond_shifted_mean = jnp.exp(cond_log_space_mean + jnp.diag(cond_log_space_cov) / 2)
    cond_mean = cond_shifted_mean + translation

    mean_sum = cond_log_space_mean[:, None] + cond_log_space_mean[None, :]
    var_sum = jnp.diag(cond_log_space_cov)[:, None] + jnp.diag(cond_log_space_cov)[None, :]
    scaling_factor = jnp.exp(mean_sum + var_sum / 2)
    cond_cov = scaling_factor * jnp.expm1(cond_log_space_cov)

    return cond_mean, cond_cov
