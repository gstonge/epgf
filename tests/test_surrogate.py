"""
Tests for surrogate likelihood functions.

Tests verify:
1. Loglikelihood functions return appropriate values
2. Analytical gradients match JAX autodiff gradients
3. Edge cases (near-singular covariance, data far from mean)
"""
import pytest
import jax
import jax.numpy as jnp
from epgf.model.surrogate import (
    normal_loglikelihood,
    normal_grad_loglikelihood,
    lognormal_loglikelihood,
    lognormal_grad_loglikelihood,
    extract_lognormal_params
)


class TestNormalLoglikelihood:
    """Tests for multivariate normal log-likelihood."""

    def test_identity_covariance_2d(self):
        """Test with 2D identity covariance."""
        mean = jnp.array([0.0, 0.0])
        cov = jnp.eye(2)
        data = jnp.array([0.0, 0.0])
        
        ll = normal_loglikelihood(mean, cov, data)
        
        # At mean, log-likelihood should be -dim/2 * log(2*pi) - log(det(cov))/2
        expected = -2 / 2 * jnp.log(2 * jnp.pi)
        assert jnp.allclose(ll, expected, rtol=1e-6)

    def test_diagonal_covariance_5d(self):
        """Test with 5D diagonal covariance."""
        mean = jnp.ones(5)
        cov = jnp.diag(jnp.array([1.0, 2.0, 0.5, 3.0, 1.5]))
        data = mean.copy()
        
        ll = normal_loglikelihood(mean, cov, data)
        
        # At mean, ll = -dim/2 * log(2*pi) - log(det(cov))/2
        logdet = jnp.sum(jnp.log(jnp.diag(cov)))
        expected = -5 / 2 * jnp.log(2 * jnp.pi) - logdet / 2
        assert jnp.allclose(ll, expected, rtol=1e-6)

    def test_full_covariance_3d(self):
        """Test with 3D full covariance matrix."""
        mean = jnp.array([1.0, 2.0, 3.0])
        # Construct a positive definite covariance
        A = jnp.array([[2.0, 0.5, 0.3],
                       [0.5, 1.5, 0.2],
                       [0.3, 0.2, 1.0]])
        cov = A @ A.T
        data = jnp.array([1.5, 2.2, 2.8])
        
        ll = normal_loglikelihood(mean, cov, data)
        
        # Just verify it returns a finite value
        assert jnp.isfinite(ll)
        # Log-likelihood should be negative for data away from mean
        assert ll < 0

    def test_data_far_from_mean(self):
        """Test with data far from mean."""
        mean = jnp.zeros(3)
        cov = jnp.eye(3)
        data_close = jnp.array([0.1, 0.1, 0.1])
        data_far = jnp.array([10.0, 10.0, 10.0])
        
        ll_close = normal_loglikelihood(mean, cov, data_close)
        ll_far = normal_loglikelihood(mean, cov, data_far)
        
        # Data far from mean should have much lower likelihood
        assert ll_far < ll_close
        assert ll_close - ll_far > 100  # Should be significantly different

    def test_near_singular_covariance(self):
        """Test with near-singular covariance matrix."""
        mean = jnp.array([0.0, 0.0])
        # Nearly singular matrix
        cov = jnp.array([[1.0, 0.9999],
                         [0.9999, 1.0]])
        data = jnp.array([1.0, 1.0])
        
        ll = normal_loglikelihood(mean, cov, data)
        
        # Should still return a finite value
        assert jnp.isfinite(ll)


class TestNormalGradLoglikelihood:
    """Tests for analytical gradients of normal log-likelihood."""

    def test_gradient_vs_autodiff_simple(self):
        """Compare analytical gradient with JAX autodiff for simple case."""
        # Define a parametric model: mean = theta, cov = identity
        def mean_func(theta):
            return theta
        
        def cov_func(theta):
            return jnp.eye(len(theta))
        
        def loglik(theta, data):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return normal_loglikelihood(mean, cov, data)
        
        theta = jnp.array([1.0, 2.0, 3.0])
        data = jnp.array([1.5, 2.5, 2.8])
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = normal_grad_loglikelihood(mean, dmean, cov, dcov, data)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_vs_autodiff_diagonal_cov(self):
        """Compare gradients with parametric diagonal covariance."""
        # mean = theta[:dim], cov = diag(exp(theta[dim:]))
        dim = 4
        
        def mean_func(theta):
            return theta[:dim]
        
        def cov_func(theta):
            return jnp.diag(jnp.exp(theta[dim:]))
        
        def loglik(theta, data):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return normal_loglikelihood(mean, cov, data)
        
        theta = jnp.array([1.0, 2.0, 0.5, 1.5,  # means
                          0.0, 0.1, -0.2, 0.3])  # log-variances
        data = jnp.array([1.2, 1.8, 0.6, 1.4])
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = normal_grad_loglikelihood(mean, dmean, cov, dcov, data)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_vs_autodiff_full_cov(self):
        """Compare gradients with parametric full covariance."""
        dim = 3
        
        def mean_func(theta):
            return theta[:dim]
        
        def cov_func(theta):
            # Construct covariance from Cholesky factors
            L_diag = jnp.exp(theta[dim:dim+3])
            L_lower = theta[dim+3:]
            L = jnp.diag(L_diag)
            L = L.at[1, 0].set(L_lower[0])
            L = L.at[2, 0].set(L_lower[1])
            L = L.at[2, 1].set(L_lower[2])
            return L @ L.T
        
        def loglik(theta, data):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return normal_loglikelihood(mean, cov, data)
        
        theta = jnp.array([1.0, 2.0, 1.5,      # means
                          0.0, 0.0, 0.0,       # log-diag
                          0.1, 0.05, -0.05])   # lower triangle
        data = jnp.array([1.1, 2.1, 1.4])
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = normal_grad_loglikelihood(mean, dmean, cov, dcov, data)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_data_far_from_mean(self):
        """Test gradient with data far from mean."""
        def mean_func(theta):
            return theta
        
        def cov_func(theta):
            return jnp.eye(len(theta))
        
        def loglik(theta, data):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return normal_loglikelihood(mean, cov, data)
        
        theta = jnp.array([0.0, 0.0])
        data = jnp.array([10.0, -8.0])
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = normal_grad_loglikelihood(mean, dmean, cov, dcov, data)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)


class TestLognormalLoglikelihood:
    """Tests for lognormal log-likelihood."""

    def test_lognormal_basic(self):
        """Test basic lognormal likelihood."""
        mean = jnp.array([2.0, 3.0])
        cov = jnp.eye(2)
        data = jnp.array([2.5, 3.2])
        translation = -0.5
        
        ll = lognormal_loglikelihood(mean, cov, data, translation)
        
        # Should return finite value
        assert jnp.isfinite(ll)

    def test_lognormal_parameter_extraction(self):
        """Test that lognormal parameter extraction is consistent."""
        mean = jnp.array([5.0, 10.0, 15.0])
        cov = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
        translation = -0.5
        
        params = extract_lognormal_params(mean, cov, translation)
        
        # Check that all required parameters are present
        assert 'log_space_mean' in params
        assert 'log_space_cov' in params
        assert 'shifted_mean' in params
        assert params['dim'] == 3
        
        # Check that log_space_cov is positive definite
        eigvals = jnp.linalg.eigvals(params['log_space_cov'])
        assert jnp.all(eigvals > 0)

    def test_lognormal_vs_normal_relationship(self):
        """Test that lognormal reduces to normal in log-space."""
        mean = jnp.array([5.0, 10.0])
        cov = jnp.diag(jnp.array([1.0, 2.0]))
        data = jnp.array([6.0, 11.0])
        translation = -0.5
        
        # Lognormal likelihood
        ll_lognormal = lognormal_loglikelihood(mean, cov, data, translation)
        
        # Extract log-space parameters
        params = extract_lognormal_params(mean, cov, translation)
        log_space_mean = params['log_space_mean']
        log_space_cov = params['log_space_cov']
        
        # Transform data
        transformed_data = jnp.log(data - translation)
        
        # Normal likelihood in log-space
        ll_normal = normal_loglikelihood(log_space_mean, log_space_cov, transformed_data)
        
        # Jacobian correction
        jacobian_term = -jnp.sum(jnp.log(data - translation))
        
        # Should match (up to Jacobian)
        assert jnp.allclose(ll_lognormal, ll_normal + jacobian_term, rtol=1e-6)

    def test_lognormal_different_translations(self):
        """Test lognormal with different translation values."""
        mean = jnp.array([10.0, 20.0])
        cov = jnp.eye(2) * 2.0
        data = jnp.array([12.0, 22.0])
        
        ll_default = lognormal_loglikelihood(mean, cov, data, translation=-0.5)
        ll_zero = lognormal_loglikelihood(mean, cov, data, translation=0.0)
        ll_neg1 = lognormal_loglikelihood(mean, cov, data, translation=-1.0)
        
        # All should be finite
        assert jnp.isfinite(ll_default)
        assert jnp.isfinite(ll_zero)
        assert jnp.isfinite(ll_neg1)
        
        # Should produce different values
        assert not jnp.allclose(ll_default, ll_zero, rtol=1e-3)


class TestLognormalGradLoglikelihood:
    """Tests for analytical gradients of lognormal log-likelihood."""

    def test_gradient_vs_autodiff_simple(self):
        """Compare analytical gradient with JAX autodiff for lognormal."""
        def mean_func(theta):
            return jnp.exp(theta)
        
        def cov_func(theta):
            return jnp.diag(jnp.ones(len(theta)))
        
        def loglik(theta, data, translation):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return lognormal_loglikelihood(mean, cov, data, translation)
        
        theta = jnp.array([1.0, 1.5, 2.0])
        data = jnp.array([5.0, 8.0, 12.0])
        translation = -0.5
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data, translation)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_vs_autodiff_diagonal_cov(self):
        """Compare gradients with parametric diagonal covariance for lognormal."""
        dim = 4
        
        def mean_func(theta):
            return jnp.exp(theta[:dim])
        
        def cov_func(theta):
            return jnp.diag(jnp.exp(theta[dim:]))
        
        def loglik(theta, data, translation):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return lognormal_loglikelihood(mean, cov, data, translation)
        
        theta = jnp.array([1.0, 1.5, 2.0, 1.8,   # log-means
                          0.0, 0.1, -0.1, 0.2])   # log-variances
        data = jnp.array([4.0, 6.0, 10.0, 8.0])
        translation = -0.5
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data, translation)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_vs_autodiff_full_cov(self):
        """Compare gradients with full covariance for lognormal."""
        dim = 3
        
        def mean_func(theta):
            return jnp.exp(theta[:dim])
        
        def cov_func(theta):
            L_diag = jnp.exp(theta[dim:dim+3])
            L_lower = theta[dim+3:]
            L = jnp.diag(L_diag)
            L = L.at[1, 0].set(L_lower[0])
            L = L.at[2, 0].set(L_lower[1])
            L = L.at[2, 1].set(L_lower[2])
            return L @ L.T
        
        def loglik(theta, data, translation):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return lognormal_loglikelihood(mean, cov, data, translation)
        
        theta = jnp.array([1.5, 2.0, 2.2,      # log-means
                          0.0, 0.0, 0.0,        # log-diag
                          0.1, 0.05, -0.05])    # lower triangle
        data = jnp.array([8.0, 12.0, 15.0])
        translation = 0.0
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data, translation)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)

    def test_gradient_data_far_from_mean(self):
        """Test gradient with data far from mean for lognormal."""
        def mean_func(theta):
            return jnp.exp(theta) * 10.0
        
        def cov_func(theta):
            return jnp.diag(jnp.ones(len(theta)) * 2.0)
        
        def loglik(theta, data, translation):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return lognormal_loglikelihood(mean, cov, data, translation)
        
        theta = jnp.array([1.0, 1.0])
        data = jnp.array([100.0, 5.0])  # One far, one close
        translation = -0.5
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data, translation)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = lognormal_grad_loglikelihood(mean, dmean, cov, dcov, data, translation)
        
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-6)


class TestEdgeCases:
    """Test edge cases for both distributions."""

    def test_high_dimensional(self):
        """Test with higher dimensional data."""
        dim = 20
        mean = jnp.ones(dim) * 5.0
        cov = jnp.eye(dim) * 2.0
        data = mean + jnp.linspace(-1, 1, dim)
        
        # Normal
        ll_normal = normal_loglikelihood(mean, cov, data)
        assert jnp.isfinite(ll_normal)
        
        # Lognormal (data must be > translation)
        data_positive = jnp.abs(data) + 1.0
        mean_positive = jnp.abs(mean) + 1.0
        ll_lognormal = lognormal_loglikelihood(mean_positive, cov, data_positive, translation=-0.5)
        assert jnp.isfinite(ll_lognormal)

    def test_near_singular_with_gradient(self):
        """Test gradient computation with near-singular covariance."""
        def mean_func(theta):
            return theta
        
        def cov_func(theta):
            # Near-singular covariance
            return jnp.array([[1.0, 0.999],
                             [0.999, 1.0]])
        
        def loglik(theta, data):
            mean = mean_func(theta)
            cov = cov_func(theta)
            return normal_loglikelihood(mean, cov, data)
        
        theta = jnp.array([0.0, 0.0])
        data = jnp.array([1.0, 1.0])
        
        # JAX gradient
        jax_grad = jax.grad(loglik)(theta, data)
        
        # Analytical gradient
        mean = mean_func(theta)
        cov = cov_func(theta)
        dmean = jax.jacfwd(mean_func)(theta)
        dcov = jax.jacfwd(cov_func)(theta)
        analytical_grad = normal_grad_loglikelihood(mean, dmean, cov, dcov, data)
        
        # Both should be finite
        assert jnp.all(jnp.isfinite(jax_grad))
        assert jnp.all(jnp.isfinite(analytical_grad))
        
        # And should match (looser tolerance for near-singular case)
        assert jnp.allclose(jax_grad, analytical_grad, rtol=1e-4)
