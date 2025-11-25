"""
Tests for surrogate quantile functions.

Tests verify:
1. Normal quantiles return correct values
2. Lognormal quantiles return correct values
3. Proper broadcasting for scalar vs vector parameters
4. Different translation values for lognormal
5. End-to-end: mean/cov → quantiles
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
        cov = 4.0  # variance, so std=2
        q = 0.5

        result = normal_quantiles(q, mean, cov)

        # Median of normal distribution equals mean
        assert jnp.allclose(result, mean, rtol=1e-6)

    def test_scalar_parameters_multiple_quantiles(self):
        """Test multiple quantiles with scalar parameters."""
        mean = 0.0
        cov = 1.0  # variance=1, std=1
        q = jnp.array([0.025, 0.5, 0.975])

        result = normal_quantiles(q, mean, cov)

        # Compare with direct calculation
        std = jnp.sqrt(cov)
        expected = mean + std * norm.ppf(q)
        assert jnp.allclose(result, expected, rtol=1e-6)

        # Check shape
        assert result.shape == (3,)

    def test_vector_parameters_single_quantile(self):
        """Test single quantile with vector parameters."""
        mean = jnp.array([1.0, 2.0, 3.0])
        cov = jnp.array([0.25, 1.0, 2.25])  # variances, so std=[0.5, 1.0, 1.5]
        q = 0.5

        result = normal_quantiles(q, mean, cov)

        # Median should equal mean for each distribution
        assert jnp.allclose(result, mean, rtol=1e-6)
        assert result.shape == (3,)

    def test_vector_parameters_multiple_quantiles(self):
        """Test multiple quantiles with vector parameters."""
        mean = jnp.array([0.0, 5.0])
        cov = jnp.array([1.0, 4.0])  # variances, so std=[1.0, 2.0]
        q = jnp.array([0.25, 0.5, 0.75])

        result = normal_quantiles(q, mean, cov)

        # Check shape: (num_quantiles, num_distributions)
        assert result.shape == (3, 2)

        # Verify median row
        assert jnp.allclose(result[1, :], mean, rtol=1e-6)

        # Verify values using direct calculation
        std = jnp.sqrt(cov)
        z = norm.ppf(q)[:, None]
        expected = mean[None, :] + std[None, :] * z
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_2d_covariance_matrix(self):
        """Test with 2D covariance matrix (diagonal extracted)."""
        mean = jnp.array([0.0, 5.0])
        cov = jnp.array([[1.0, 0.5],
                         [0.5, 4.0]])  # off-diagonal ignored
        q = jnp.array([0.25, 0.5, 0.75])

        result = normal_quantiles(q, mean, cov)

        # Check shape
        assert result.shape == (3, 2)

        # Verify using diagonal only
        std = jnp.sqrt(jnp.diag(cov))
        z = norm.ppf(q)[:, None]
        expected = mean[None, :] + std[None, :] * z
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_quantile_ordering(self):
        """Test that quantiles are properly ordered."""
        mean = 2.0
        cov = 2.25  # variance, std=1.5
        q = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])

        result = normal_quantiles(q, mean, cov)

        # Quantiles should be strictly increasing
        assert jnp.all(jnp.diff(result) > 0)

    def test_extreme_quantiles(self):
        """Test extreme quantile values."""
        mean = 0.0
        cov = 1.0  # variance=1, std=1
        q = jnp.array([0.001, 0.999])

        result = normal_quantiles(q, mean, cov)

        std = jnp.sqrt(cov)
        # Should be far from mean
        assert result[0] < mean - 3 * std
        assert result[1] > mean + 3 * std


class TestLognormalQuantiles:
    """Tests for lognormal distribution quantiles."""

    def test_scalar_parameters_default_translation(self):
        """Test with scalar parameters and default translation."""
        mean = 5.0
        cov = 1.0  # variance
        q = 0.5
        translation = -0.5

        result = lognormal_quantiles(q, mean, cov, translation)

        # Compute expected via extract_lognormal_params
        params = extract_lognormal_params(mean, cov, translation)
        expected = translation + jnp.exp(params['log_space_mean'])
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_scalar_parameters_multiple_quantiles(self):
        """Test multiple quantiles with scalar parameters."""
        mean = 5.0
        cov = 1.0
        q = jnp.array([0.025, 0.5, 0.975])
        translation = -0.5

        result = lognormal_quantiles(q, mean, cov, translation)

        # Direct calculation
        params = extract_lognormal_params(mean, cov, translation)
        z = norm.ppf(q)
        expected = translation + jnp.exp(params['log_space_mean'] + params['log_space_std'] * z)
        assert jnp.allclose(result, expected, rtol=1e-6)

        # Check shape
        assert result.shape == (3,)

    def test_vector_parameters_single_quantile(self):
        """Test single quantile with vector parameters."""
        mean = jnp.array([2.0, 5.0, 10.0])
        cov = jnp.array([0.5, 1.0, 2.0])  # variances
        q = 0.5
        translation = -0.5

        result = lognormal_quantiles(q, mean, cov, translation)

        # Median: translation + exp(log_space_mean)
        params = extract_lognormal_params(mean, cov, translation)
        expected = translation + jnp.exp(params['log_space_mean'])
        assert jnp.allclose(result, expected, rtol=1e-6)
        assert result.shape == (3,)

    def test_vector_parameters_multiple_quantiles(self):
        """Test multiple quantiles with vector parameters."""
        mean = jnp.array([5.0, 10.0])
        cov = jnp.array([1.0, 2.0])
        q = jnp.array([0.25, 0.5, 0.75])
        translation = 0.0

        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape: (num_quantiles, num_distributions)
        assert result.shape == (3, 2)

        # Verify using direct calculation
        params = extract_lognormal_params(mean, cov, translation)
        z = norm.ppf(q)[:, None]
        expected = translation + jnp.exp(params['log_space_mean'][None, :] + params['log_space_std'][None, :] * z)
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_2d_covariance_matrix(self):
        """Test with 2D covariance matrix (diagonal extracted for marginals)."""
        mean = jnp.array([5.0, 10.0])
        cov = jnp.array([[1.0, 0.3],
                         [0.3, 2.0]])  # off-diagonal ignored for marginal quantiles
        q = jnp.array([0.25, 0.5, 0.75])
        translation = -0.5

        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape
        assert result.shape == (3, 2)

        # Verify using diagonal variances only
        cov_diag = jnp.diag(cov)
        params = extract_lognormal_params(mean, cov_diag, translation)
        z = norm.ppf(q)[:, None]
        expected = translation + jnp.exp(params['log_space_mean'][None, :] + params['log_space_std'][None, :] * z)
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_different_translations(self):
        """Test with different translation values."""
        mean = 5.0
        cov = 1.0
        q = 0.5

        # Test three different translations
        translations = [-1.0, -0.5, 0.0]
        results = []

        for trans in translations:
            result = lognormal_quantiles(q, mean, cov, trans)
            results.append(result)

        # All should be finite
        assert all(jnp.isfinite(r) for r in results)
        
        # All should be above their respective translations
        for r, trans in zip(results, translations):
            assert r > trans
        
        # Results should differ (moment matching changes with translation)
        assert not jnp.allclose(results[0], results[1])
        assert not jnp.allclose(results[1], results[2])

    def test_quantile_ordering(self):
        """Test that quantiles are properly ordered."""
        mean = 5.0
        cov = 1.0
        q = jnp.array([0.1, 0.3, 0.5, 0.7, 0.9])
        translation = -0.5

        result = lognormal_quantiles(q, mean, cov, translation)

        # Quantiles should be strictly increasing
        assert jnp.all(jnp.diff(result) > 0)

    def test_translation_as_lower_bound(self):
        """Test that all quantiles are above translation."""
        mean = 5.0
        cov = 2.0
        q = jnp.array([0.001, 0.5, 0.999])
        translation = -2.0

        result = lognormal_quantiles(q, mean, cov, translation)

        # All values should be strictly greater than translation
        assert jnp.all(result > translation)


class TestEndToEndQuantiles:
    """End-to-end tests: mean/cov → quantiles."""

    def test_normal_2d(self):
        """Test 2D normal quantiles."""
        mean = jnp.array([5.0, 10.0])
        cov = jnp.diag(jnp.array([1.0, 4.0]))

        q = jnp.array([0.025, 0.5, 0.975])
        result = normal_quantiles(q, mean, cov)

        # Check shape
        assert result.shape == (3, 2)

        # Median should equal mean
        assert jnp.allclose(result[1, :], mean, rtol=1e-6)

    def test_lognormal_2d(self):
        """Test 2D lognormal quantiles from target mean/cov."""
        mean = jnp.array([5.0, 10.0])
        cov = jnp.diag(jnp.array([1.0, 4.0]))
        translation = -0.5

        q = jnp.array([0.025, 0.5, 0.975])
        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape
        assert result.shape == (3, 2)

        # All values should be above translation
        assert jnp.all(result > translation)

        # Median should be close to target mean (approximate due to moment matching)
        median_values = result[1, :]
        assert jnp.allclose(median_values, mean, rtol=0.2)

    def test_lognormal_single_dimension(self):
        """Test 1D lognormal quantiles."""
        mean = 8.0
        cov = 2.0
        translation = 0.0

        q = jnp.array([0.1, 0.5, 0.9])
        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape
        assert result.shape == (3,)

        # All values should be positive (translation = 0)
        assert jnp.all(result > 0)

    def test_diagonal_covariance_multiple_dimensions(self):
        """Test higher dimensional with diagonal covariance."""
        mean = jnp.array([2.0, 5.0, 10.0, 20.0])
        cov = jnp.diag(jnp.array([0.5, 1.0, 2.0, 4.0]))
        translation = -0.5

        # Compute median
        q = 0.5
        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape
        assert result.shape == (4,)

        # All values should be above translation
        assert jnp.all(result > translation)

        # Monotonicity check (since means are increasing)
        assert jnp.all(jnp.diff(result) > 0)

    def test_credible_intervals(self):
        """Test computing 95% credible intervals."""
        mean = jnp.array([15.0, 25.0])
        cov = jnp.diag(jnp.array([3.0, 5.0]))
        translation = -0.5

        # Compute 95% credible interval
        q = jnp.array([0.025, 0.975])
        result = lognormal_quantiles(q, mean, cov, translation)

        # Check shape: (2 quantiles, 2 distributions)
        assert result.shape == (2, 2)

        # Lower bound should be less than upper bound for each distribution
        assert jnp.all(result[0, :] < result[1, :])

        # Median should be between bounds
        median = lognormal_quantiles(0.5, mean, cov, translation)
        assert jnp.all(result[0, :] < median)
        assert jnp.all(median < result[1, :])
