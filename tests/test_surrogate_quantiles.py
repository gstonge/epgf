"""
Tests for surrogate quantile functions.

Tests verify:
1. Normal quantiles return correct values
2. Lognormal quantiles return correct values
3. Proper broadcasting for scalar vs vector parameters
4. Different translation values for lognormal
5. End-to-end: mean/cov → extract_lognormal_params → quantiles
"""
import pytest
import jax.numpy as jnp
from jax.scipy.stats import norm
from epgf.model.surrogate import (
    normal_quantiles,
    lognormal_quantiles,
    extract_lognormal_params
)


class TestNormalQuantiles:
    """Tests for normal distribution quantiles."""

    def test_scalar_parameters_median(self):
        """Test median with scalar parameters."""
        mean = 5.0
        std = 2.0
        q = 0.5
        
        result = normal_quantiles(q, mean, std)
        
        # Median of normal distribution equals mean
        assert jnp.allclose(result, mean, rtol=1e-6)

    def test_scalar_parameters_multiple_quantiles(self):
        """Test multiple quantiles with scalar parameters."""
        mean = 0.0
        std = 1.0
        q = jnp.array([0.025, 0.5, 0.975])
        
        result = normal_quantiles(q, mean, std)
        
        # Compare with direct calculation
        expected = mean + std * norm.ppf(q)
        assert jnp.allclose(result, expected, rtol=1e-6)
        
        # Check shape
        assert result.shape == (3,)

    def test_vector_parameters_single_quantile(self):
        """Test single quantile with vector parameters."""
        mean = jnp.array([1.0, 2.0, 3.0])
        std = jnp.array([0.5, 1.0, 1.5])
        q = 0.5
        
        result = normal_quantiles(q, mean, std)
        
        # Median should equal mean for each distribution
        assert jnp.allclose(result, mean, rtol=1e-6)
        assert result.shape == (3,)

    def test_vector_parameters_multiple_quantiles(self):
        """Test multiple quantiles with vector parameters."""
        mean = jnp.array([0.0, 5.0])
        std = jnp.array([1.0, 2.0])
        q = jnp.array([0.25, 0.5, 0.75])
        
        result = normal_quantiles(q, mean, std)
        
        # Check shape: (num_quantiles, num_distributions)
        assert result.shape == (3, 2)
        
        # Verify median row
        assert jnp.allclose(result[1, :], mean, rtol=1e-6)
        
        # Verify values using direct calculation
        z = norm.ppf(q)[:, None]
        expected = mean[None, :] + std[None, :] * z
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_quantile_ordering(self):
        """Test that quantiles are properly ordered."""
        mean = 2.0
        std = 1.5
        q = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
        
        result = normal_quantiles(q, mean, std)
        
        # Quantiles should be strictly increasing
        assert jnp.all(jnp.diff(result) > 0)

    def test_extreme_quantiles(self):
        """Test extreme quantile values."""
        mean = 0.0
        std = 1.0
        q = jnp.array([0.001, 0.999])
        
        result = normal_quantiles(q, mean, std)
        
        # Should be far from mean
        assert result[0] < mean - 3 * std
        assert result[1] > mean + 3 * std


class TestLognormalQuantiles:
    """Tests for lognormal distribution quantiles."""

    def test_scalar_parameters_default_translation(self):
        """Test with scalar parameters and default translation."""
        log_space_mean = 1.0
        log_space_std = 0.5
        q = 0.5
        translation = -0.5
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Median of lognormal: translation + exp(μ)
        expected = translation + jnp.exp(log_space_mean)
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_scalar_parameters_multiple_quantiles(self):
        """Test multiple quantiles with scalar parameters."""
        log_space_mean = 0.0
        log_space_std = 1.0
        q = jnp.array([0.025, 0.5, 0.975])
        translation = -0.5
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Direct calculation
        z = norm.ppf(q)
        expected = translation + jnp.exp(log_space_mean + log_space_std * z)
        assert jnp.allclose(result, expected, rtol=1e-6)
        
        # Check shape
        assert result.shape == (3,)

    def test_vector_parameters_single_quantile(self):
        """Test single quantile with vector parameters."""
        log_space_mean = jnp.array([0.5, 1.0, 1.5])
        log_space_std = jnp.array([0.3, 0.5, 0.7])
        q = 0.5
        translation = -0.5
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Median: translation + exp(μ)
        expected = translation + jnp.exp(log_space_mean)
        assert jnp.allclose(result, expected, rtol=1e-6)
        assert result.shape == (3,)

    def test_vector_parameters_multiple_quantiles(self):
        """Test multiple quantiles with vector parameters."""
        log_space_mean = jnp.array([0.0, 1.0])
        log_space_std = jnp.array([0.5, 1.0])
        q = jnp.array([0.25, 0.5, 0.75])
        translation = 0.0
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Check shape: (num_quantiles, num_distributions)
        assert result.shape == (3, 2)
        
        # Verify using direct calculation
        z = norm.ppf(q)[:, None]
        expected = translation + jnp.exp(log_space_mean[None, :] + log_space_std[None, :] * z)
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_different_translations(self):
        """Test with different translation values."""
        log_space_mean = 1.0
        log_space_std = 0.5
        q = 0.5
        
        # Test three different translations
        translations = [-1.0, -0.5, 0.0]
        results = []
        
        for trans in translations:
            result = lognormal_quantiles(q, log_space_mean, log_space_std, trans)
            results.append(result)
        
        # All should differ by the translation amount
        assert jnp.allclose(results[1] - results[0], -0.5 - (-1.0), rtol=1e-6)
        assert jnp.allclose(results[2] - results[1], 0.0 - (-0.5), rtol=1e-6)

    def test_quantile_ordering(self):
        """Test that quantiles are properly ordered."""
        log_space_mean = 1.0
        log_space_std = 0.8
        q = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
        translation = -0.5
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Quantiles should be strictly increasing
        assert jnp.all(jnp.diff(result) > 0)

    def test_translation_as_lower_bound(self):
        """Test that all quantiles are above translation."""
        log_space_mean = 0.5
        log_space_std = 1.0
        q = jnp.array([0.001, 0.5, 0.999])
        translation = -2.0
        
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # All values should be strictly greater than translation
        assert jnp.all(result > translation)


class TestEndToEndQuantiles:
    """End-to-end tests: mean/cov → extract params → quantiles."""

    def test_normal_to_lognormal_2d(self):
        """Test 2D case from target mean/cov to lognormal quantiles."""
        # Target moments
        mean = jnp.array([5.0, 10.0])
        cov = jnp.diag(jnp.array([1.0, 4.0]))
        translation = -0.5
        
        # Extract log-space parameters
        params = extract_lognormal_params(mean, cov, translation)
        log_space_mean = params['log_space_mean']
        log_space_std = params['log_space_std']
        
        # Compute quantiles
        q = jnp.array([0.025, 0.5, 0.975])
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Check shape
        assert result.shape == (3, 2)
        
        # Median should be close to target mean (moment matching property)
        # Note: exact only for untranslated lognormal, approximate for translated
        median_values = result[1, :]
        # This is an approximation check
        assert jnp.allclose(median_values, mean, rtol=0.2)

    def test_normal_to_lognormal_single_dimension(self):
        """Test 1D case from target mean/cov to lognormal quantiles."""
        # Target moments
        mean = jnp.array([8.0])
        cov = jnp.array([[2.0]])
        translation = 0.0
        
        # Extract log-space parameters
        params = extract_lognormal_params(mean, cov, translation)
        log_space_mean = params['log_space_mean'][0]
        log_space_std = params['log_space_std'][0]
        
        # Compute quantiles
        q = jnp.array([0.1, 0.5, 0.9])
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Check shape
        assert result.shape == (3,)
        
        # All values should be positive (translation = 0)
        assert jnp.all(result > 0)

    def test_diagonal_covariance_multiple_dimensions(self):
        """Test higher dimensional diagonal covariance."""
        # Target moments
        mean = jnp.array([2.0, 5.0, 10.0, 20.0])
        cov = jnp.diag(jnp.array([0.5, 1.0, 2.0, 4.0]))
        translation = -0.5
        
        # Extract log-space parameters
        params = extract_lognormal_params(mean, cov, translation)
        log_space_mean = params['log_space_mean']
        log_space_std = params['log_space_std']
        
        # Compute median
        q = 0.5
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Check shape
        assert result.shape == (4,)
        
        # All values should be above translation
        assert jnp.all(result > translation)
        
        # Monotonicity check (since means are increasing)
        assert jnp.all(jnp.diff(result) > 0)

    def test_credible_intervals(self):
        """Test computing 95% credible intervals."""
        # Target moments
        mean = jnp.array([15.0, 25.0])
        cov = jnp.diag(jnp.array([3.0, 5.0]))
        translation = -0.5
        
        # Extract log-space parameters
        params = extract_lognormal_params(mean, cov, translation)
        log_space_mean = params['log_space_mean']
        log_space_std = params['log_space_std']
        
        # Compute 95% credible interval
        q = jnp.array([0.025, 0.975])
        result = lognormal_quantiles(q, log_space_mean, log_space_std, translation)
        
        # Check shape: (2 quantiles, 2 distributions)
        assert result.shape == (2, 2)
        
        # Lower bound should be less than upper bound for each distribution
        assert jnp.all(result[0, :] < result[1, :])
        
        # Median should be between bounds
        median = lognormal_quantiles(0.5, log_space_mean, log_space_std, translation)
        assert jnp.all(result[0, :] < median)
        assert jnp.all(median < result[1, :])
