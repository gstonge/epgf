"""
Surrogate likelihood functions for epidemiological models.

This module provides multivariate normal and lognormal surrogate likelihoods
with their analytical gradients for Bayesian inference.
"""

import jax
import jax.numpy as jnp
import jax.random as random
from jax.scipy.stats import norm


def extract_lognormal_params(mean, cov, translation=-0.5):
    """
    Extract lognormal distribution parameters via moment matching.

    Parameters
    ----------
    mean : array
        Target mean vector
    cov : array
        Target covariance matrix
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -0.5

    Returns
    -------
    params : dict
        Dictionary containing:
        - shifted_mean : array
        - target_var : array (diagonal of cov)
        - log_space_var : array
        - log_space_std : array
        - log_space_mean : array
        - log_space_cov : array
        - scaling_factor : array
        - dim : int
    """
    dim = mean.shape[0]
    shifted_mean = mean - translation
    target_var = jnp.diag(cov)

    log_space_var = jnp.log1p(target_var / shifted_mean**2)
    log_space_std = jnp.sqrt(log_space_var)
    log_space_mean = jnp.log(shifted_mean) - log_space_var / 2

    mean_sum = log_space_mean[:, None] + log_space_mean[None, :]
    var_sum = log_space_var[:, None] + log_space_var[None, :]
    scaling_factor = jnp.exp(mean_sum + var_sum / 2)

    std_product = log_space_std[:, None] * log_space_std[None, :]
    log_space_corr = jnp.log1p(cov / scaling_factor) / std_product

    log_space_cov = jnp.diag(log_space_std) @ log_space_corr @ jnp.diag(log_space_std)

    return {
        'shifted_mean': shifted_mean,
        'target_var': target_var,
        'log_space_var': log_space_var,
        'log_space_std': log_space_std,
        'log_space_mean': log_space_mean,
        'log_space_cov': log_space_cov,
        'scaling_factor': scaling_factor,
        'dim': dim
    }

#=============================
# Likelihood evaluation
#=============================

def _normal_loglikelihood_gradients(mean, cov, data):
    """
    Compute gradient vectors/matrices for multivariate normal log-likelihood.
    Helper function that computes gradients w.r.t. mean and covariance.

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
    """
    cov_inv = jnp.linalg.inv(cov)
    v = data - mean
    cov_inv_v = cov_inv @ v
    grad_wrt_cov = -0.5 * cov_inv + 0.5 * (cov_inv @ jnp.outer(v, v) @ cov_inv)
    return cov_inv_v, grad_wrt_cov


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
        Log-likelihood value
    """
    dim = mean.shape[0]
    s, logdet = jnp.linalg.slogdet(cov)
    v = data - mean
    cov_inv_v = jnp.linalg.solve(cov, v)

    ll = -dim * jnp.log(2 * jnp.pi) / 2 - logdet / 2 - jnp.dot(v, cov_inv_v) / 2
    return ll


def normal_grad_loglikelihood(mean, dmean, cov, dcov, data):
    """
    Compute analytical gradient of normal log-likelihood.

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
    grad_wrt_mean, grad_wrt_cov = _normal_loglikelihood_gradients(mean, cov, data)

    # Chain with parameter Jacobians
    grad_mean_dict = jax.tree.map(lambda dm: jnp.dot(grad_wrt_mean, dm), dmean)
    # For covariance: contract over matrix dimensions, keep parameter dimensions
    grad_cov_dict = jax.tree.map(lambda dc: jnp.einsum('ij,ij...->...', grad_wrt_cov, dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient


def sample_lognormal(mean, cov, seed, num_samples, translation=-0.5):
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
    seed : int
        Seed for random number generator
    num_samples : int
        Number of samples to generate
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -0.5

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
    >>> samples = sample_lognormal(mean, cov, seed=42, num_samples=1000)
    """
    # Extract underlying normal distribution parameters via moment matching
    params = extract_lognormal_params(mean, cov, translation)
    mu = params['log_space_mean']
    sigma = params['log_space_cov']

    # Sample from underlying normal distribution
    key = random.PRNGKey(seed)
    normal_samples = random.multivariate_normal(key, mu, sigma, shape=(num_samples,))

    # Transform to lognormal: Y = exp(X) + translation
    lognormal_samples = jnp.exp(normal_samples) + translation

    return lognormal_samples


def lognormal_loglikelihood(mean, cov, data, translation=-0.5):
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
        Translation parameter defining support [translation, ∞). Default: -0.5

    Returns
    -------
    float
        Log-likelihood value

    Notes
    -----
    If log-space covariance is not positive definite, slogdet will return
    sign <= 0 and computation may fail or return nan/inf.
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


def lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation=-0.5):
    """
    Compute analytical gradient of lognormal log-likelihood.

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
        Translation parameter. Default: -0.5

    Returns
    -------
    gradient : dict
        Gradient dict with same structure as dmean/dcov
    """
    # Use JAX autodiff to get gradients of log-space parameters w.r.t. mean and cov
    def get_log_space_params(mean, cov):
        params = extract_lognormal_params(mean, cov, translation)
        return params['log_space_mean'], params['log_space_cov']

    log_space_mean, log_space_cov = get_log_space_params(mean, cov)

    # Compute gradients of log-likelihood w.r.t. log-space parameters
    transformed_data = jnp.log(data - translation)
    grad_wrt_log_mean, grad_wrt_log_cov = _normal_loglikelihood_gradients(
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
    grad_mean_dict = jax.tree.map(lambda dm: jnp.dot(grad_target_mean, dm), dmean)
    grad_cov_dict = jax.tree.map(lambda dc: jnp.einsum('ij,ij...->...', grad_target_cov, dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient


#===========================
# Quantiles
#===========================

def lognormal_quantiles(q, log_space_mean, log_space_std, translation=-0.5):
    """
    Compute quantiles for a translated lognormal distribution.

    Parameters
    ----------
    q : array_like
        Quantile values in [0, 1]
    log_space_mean : float or array
        Mean parameter μ in log-space
    log_space_std : float or array
        Standard deviation parameter σ in log-space
    translation : float, optional
        Translation parameter defining support [translation, ∞). Default: -0.5

    Returns
    -------
    quantiles : array
        Quantile values. Shape (n,) if parameters are scalars,
        shape (n, m) if parameters are vectors of length m.
    """
    z = norm.ppf(jnp.asarray(q))
    if jnp.ndim(z) > 0 and jnp.ndim(log_space_mean) > 0:
        z = z[:, None]
    return translation + jnp.exp(log_space_mean + log_space_std * z)

def normal_quantiles(q, mean, std):
    """
    Compute quantiles for a normal distribution.

    Parameters
    ----------
    q : array_like
        Quantile values in [0, 1]
    mean : float or array
        Mean parameter μ
    std : float or array
        Standard deviation parameter σ

    Returns
    -------
    quantiles : array
        Quantile values. Shape (n,) if parameters are scalars,
        shape (n, m) if parameters are vectors of length m.
    """
    z = norm.ppf(jnp.asarray(q))
    if jnp.ndim(z) > 0 and jnp.ndim(mean) > 0:
        z = z[:, None]
    return mean + std * z

#===========================
# Conditional cumulants
#===========================

def conditional_cumulants_normal(mean, cov, data):
    """Compute conditional distribution parameters for multivariate normal.

    Given a multivariate normal distribution over n variables, computes the
    conditional distribution of the last (n - k) unobserved variables given
    observed values for the first k variables.

    The conditioning uses standard Gaussian formulas:
        μ₂|₁ = μ₂ + Σ₂₁ Σ₁₁⁻¹ (x₁ - μ₁)
        Σ₂|₁ = Σ₂₂ - Σ₂₁ Σ₁₁⁻¹ Σ₁₂

    where subscript 1 denotes the first k (observed) variables and
    subscript 2 denotes the last (n-k) unobserved variables.

    Args:
        mean (array-like): Mean vector of the full distribution, shape (n,)
        cov (array-like): Covariance matrix of the full distribution, shape (n, n)
        data (array-like): Observed values for the first k variables, shape (k,) where k < n

    Returns:
        tuple: A tuple containing:
            - cond_mean (jnp.ndarray): Conditional mean, shape (n-k,)
            - cond_cov (jnp.ndarray): Conditional covariance, shape (n-k, n-k)

    Raises:
        ValueError: If data length is invalid (empty, or >= length of mean)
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


def conditional_cumulants_lognormal(mean, cov, data, translation=-0.5):
    """Compute conditional distribution parameters for multivariate lognormal.

    Given a multivariate lognormal distribution over n variables, computes the
    conditional distribution of the last (n - k) unobserved variables given
    observed values for the first k variables.

    The method transforms to log-space, applies Gaussian conditioning formulas,
    and transforms the conditional parameters back to the original scale.

    Args:
        mean (array-like): Mean vector of the full distribution, shape (n,)
        cov (array-like): Covariance matrix of the full distribution, shape (n, n)
        data (array-like): Observed values for the first k variables, shape (k,) where k < n
        translation (float, optional): Translation parameter defining support [translation, ∞). Default: -0.5

    Returns:
        tuple: A tuple containing:
            - cond_mean (jnp.ndarray): Conditional mean, shape (n-k,)
            - cond_cov (jnp.ndarray): Conditional covariance, shape (n-k, n-k)

    Raises:
        ValueError: If data length is invalid (delegated to conditional_cumulants_normal)
    """
    params = extract_lognormal_params(mean, cov, translation)
    log_space_mean = params['log_space_mean']
    log_space_cov = params['log_space_cov']

    transformed_data = jnp.log(data - translation)

    cond_log_space_mean, cond_log_space_cov = conditional_cumulants_normal(
        log_space_mean, log_space_cov, transformed_data
    )

    cond_shifted_mean = jnp.exp(cond_log_space_mean + jnp.diag(cond_log_space_cov) / 2)
    cond_mean = cond_shifted_mean + translation

    mean_sum = cond_log_space_mean[:, None] + cond_log_space_mean[None, :]
    var_sum = jnp.diag(cond_log_space_cov)[:, None] + jnp.diag(cond_log_space_cov)[None, :]
    scaling_factor = jnp.exp(mean_sum + var_sum / 2)
    cond_cov = scaling_factor * jnp.expm1(cond_log_space_cov)

    return cond_mean, cond_cov
