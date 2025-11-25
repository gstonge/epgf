"""
Tests for conditional cumulants in surrogate module.
"""

import jax.numpy as jnp
import pytest
from epgf.model.surrogate import (
    normal_conditional_cumulants,
    lognormal_conditional_cumulants,
    extract_lognormal_params
)


def test_normal_basic_correctness():
    """Test conditional cumulants for 2D normal with analytical solution."""
    # 2D normal: X1 ~ N(1, 1), X2 ~ N(2, 4), Cov(X1,X2) = 1
    mean = jnp.array([1.0, 2.0])
    cov = jnp.array([[1.0, 1.0],
                     [1.0, 4.0]])
    
    # Condition on X1 = 1.5
    data = jnp.array([1.5])
    
    # Analytical solution: E[X2|X1=1.5] = 2 + (1/1)*(1.5-1) = 2.5
    # Var[X2|X1] = 4 - 1*(1/1)*1 = 3
    expected_mean = jnp.array([2.5])
    expected_cov = jnp.array([[3.0]])
    
    cond_mean, cond_cov = normal_conditional_cumulants(mean, cov, data)
    
    assert jnp.allclose(cond_mean, expected_mean, atol=1e-6)
    assert jnp.allclose(cond_cov, expected_cov, atol=1e-6)


def test_normal_conditioning_reduces_variance():
    """Verify that conditioning reduces or maintains variance."""
    # 3D normal with positive correlations
    mean = jnp.array([0.0, 1.0, 2.0])
    cov = jnp.array([[2.0, 0.5, 0.3],
                     [0.5, 3.0, 0.8],
                     [0.3, 0.8, 4.0]])
    
    # Condition on first variable
    data = jnp.array([0.5])
    
    cond_mean, cond_cov = normal_conditional_cumulants(mean, cov, data)
    
    # Conditional variance should be ≤ marginal variance
    marginal_var = jnp.diag(cov)[1:]
    conditional_var = jnp.diag(cond_cov)
    
    assert jnp.all(conditional_var <= marginal_var + 1e-10)


def test_normal_error_cases():
    """Test validation errors for normal conditioning."""
    mean = jnp.array([1.0, 2.0, 3.0])
    cov = jnp.eye(3)
    
    # Empty data
    with pytest.raises(ValueError, match="at least 1 observation"):
        normal_conditional_cumulants(mean, cov, jnp.array([]))
    
    # Too much data
    with pytest.raises(ValueError, match="must be less than mean length"):
        normal_conditional_cumulants(mean, cov, jnp.array([1.0, 2.0, 3.0]))
    
    # Inconsistent covariance shape
    bad_cov = jnp.eye(2)
    with pytest.raises(ValueError, match="inconsistent with mean length"):
        normal_conditional_cumulants(mean, bad_cov, jnp.array([1.0]))


def test_lognormal_basic_correctness():
    """Test lognormal conditional cumulants are positive and valid."""
    # Lognormal distribution parameters
    mean = jnp.array([2.0, 3.0, 4.0])
    cov = jnp.array([[1.0, 0.3, 0.2],
                     [0.3, 2.0, 0.4],
                     [0.2, 0.4, 3.0]])
    
    # Condition on first variable
    data = jnp.array([2.5])
    
    cond_mean, cond_cov = lognormal_conditional_cumulants(mean, cov, data)
    
    # Conditional mean should be positive (above translation)
    assert jnp.all(cond_mean > -0.5)
    
    # Conditional covariance should be positive definite
    eigenvalues = jnp.linalg.eigvalsh(cond_cov)
    assert jnp.all(eigenvalues > -1e-10)


def test_lognormal_matches_normal_in_logspace():
    """Verify lognormal conditioning matches normal conditioning in log-space."""
    mean = jnp.array([1.0, 2.0])
    cov = jnp.array([[0.5, 0.1],
                     [0.1, 1.0]])
    translation = -0.5
    
    # Observed data
    data = jnp.array([1.2])
    
    # Method 1: Use lognormal function
    cond_mean_ln, cond_cov_ln = lognormal_conditional_cumulants(mean, cov, data, translation)
    
    # Method 2: Manual transformation
    params = extract_lognormal_params(mean, cov, translation)
    log_space_mean = params['log_space_mean']
    log_space_cov = params['log_space_cov']
    
    transformed_data = jnp.log(data - translation)
    cond_log_mean, cond_log_cov = normal_conditional_cumulants(
        log_space_mean, log_space_cov, transformed_data
    )
    
    # Transform back manually
    cond_shifted_mean_manual = jnp.exp(cond_log_mean + jnp.diag(cond_log_cov) / 2)
    cond_mean_manual = cond_shifted_mean_manual + translation
    
    mean_sum = cond_log_mean[:, None] + cond_log_mean[None, :]
    var_sum = jnp.diag(cond_log_cov)[:, None] + jnp.diag(cond_log_cov)[None, :]
    scaling_factor = jnp.exp(mean_sum + var_sum / 2)
    cond_cov_manual = scaling_factor * jnp.expm1(cond_log_cov)
    
    # Should match
    assert jnp.allclose(cond_mean_ln, cond_mean_manual, atol=1e-6)
    assert jnp.allclose(cond_cov_ln, cond_cov_manual, atol=1e-6)


def test_lognormal_different_translations():
    """Test lognormal conditioning with different translation parameters."""
    mean = jnp.array([1.0, 2.0])
    cov = jnp.array([[0.5, 0.2],
                     [0.2, 1.0]])
    data = jnp.array([1.5])
    
    # Test with translation = 0
    cond_mean_0, cond_cov_0 = lognormal_conditional_cumulants(mean, cov, data, translation=0.0)
    assert jnp.all(cond_mean_0 > 0.0)
    
    # Test with translation = -1
    cond_mean_neg1, cond_cov_neg1 = lognormal_conditional_cumulants(mean, cov, data, translation=-1.0)
    assert jnp.all(cond_mean_neg1 > -1.0)
    
    # Results should differ
    assert not jnp.allclose(cond_mean_0, cond_mean_neg1)


def test_normal_multiple_conditioning():
    """Test conditioning on multiple variables."""
    # 5D normal distribution
    mean = jnp.arange(1.0, 6.0)
    cov = jnp.eye(5) + 0.3 * jnp.ones((5, 5))
    
    # Condition on first 3 variables
    data = jnp.array([1.5, 2.5, 3.5])
    
    cond_mean, cond_cov = normal_conditional_cumulants(mean, cov, data)
    
    # Should return 2D results
    assert cond_mean.shape == (2,)
    assert cond_cov.shape == (2, 2)
    
    # Conditional covariance should be positive definite
    eigenvalues = jnp.linalg.eigvalsh(cond_cov)
    assert jnp.all(eigenvalues > -1e-10)


def test_lognormal_error_delegation():
    """Verify lognormal delegates errors to normal method."""
    mean = jnp.array([1.0, 2.0])
    cov = jnp.eye(2)
    
    # Empty data should raise error from normal method
    with pytest.raises(ValueError, match="at least 1 observation"):
        lognormal_conditional_cumulants(mean, cov, jnp.array([]), translation=-0.5)
    
    # Too much data
    with pytest.raises(ValueError, match="must be less than mean length"):
        lognormal_conditional_cumulants(mean, cov, jnp.array([1.0, 2.0]), translation=-0.5)
