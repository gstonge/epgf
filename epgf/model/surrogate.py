"""
Surrogate likelihood functions for epidemiological models.

This module provides multivariate normal and lognormal surrogate likelihoods
with their analytical gradients for Bayesian inference.
"""

import jax
import jax.numpy as jnp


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
    grad_cov_dict = jax.tree.map(lambda dc: jnp.sum(grad_wrt_cov * dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient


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

    params = extract_lognormal_params(mean, cov, translation)

    shifted_mean = params['shifted_mean']
    target_var = params['target_var']
    log_space_var = params['log_space_var']
    log_space_std = params['log_space_std']
    log_space_mean = params['log_space_mean']
    log_space_cov = params['log_space_cov']
    scaling_factor = params['scaling_factor']
    dim = params['dim']

    # Transform data and compute gradients in log-space (reuse helper)
    transformed_data = jnp.log(data - translation)
    grad_wrt_log_mean, grad_wrt_log_cov = _normal_loglikelihood_gradients(
        log_space_mean, log_space_cov, transformed_data
    )

    # Intermediate derivatives
    denom = shifted_mean**2 + target_var

    dmu_dmean_diag = 1.0 / shifted_mean + target_var / (shifted_mean * denom)
    grad_mean_from_mu = grad_wrt_log_mean * dmu_dmean_diag

    dmu_dvar_diag = -0.5 / denom
    dstd_dvar_diag = 0.5 / (log_space_std * denom)
    dstd_dmean_diag = -target_var / (log_space_std * shifted_mean * denom)

    grad_mean_from_std = dstd_dmean_diag * 2.0 * jnp.sum(grad_wrt_log_cov * log_space_cov, axis=1) / log_space_std

    std_product = log_space_std[:, None] * log_space_std[None, :]
    corr_factor = 1.0 / (scaling_factor * (1.0 + cov / scaling_factor) * std_product)
    D = jnp.diag(log_space_std)
    grad_cov_from_corr = D @ grad_wrt_log_cov @ D * corr_factor

    grad_std = 2.0 * jnp.sum(grad_wrt_log_cov * log_space_cov, axis=1) / log_space_std

    grad_cov_from_std_diag = grad_std * dstd_dvar_diag
    grad_cov_from_mu_diag = grad_wrt_log_mean * dmu_dvar_diag

    # Assemble total gradients
    grad_target_mean = grad_mean_from_mu + grad_mean_from_std

    grad_target_cov = grad_cov_from_corr
    diag_contrib = grad_cov_from_std_diag + grad_cov_from_mu_diag
    grad_target_cov = grad_target_cov.at[jnp.diag_indices(dim)].add(diag_contrib)

    # Chain with parameter Jacobians
    grad_mean_dict = jax.tree.map(lambda dm: jnp.dot(grad_target_mean, dm), dmean)
    grad_cov_dict = jax.tree.map(lambda dc: jnp.sum(grad_target_cov * dc), dcov)
    gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

    return gradient
