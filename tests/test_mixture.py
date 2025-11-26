"""
Tests for mixture cumulants in utils module.
"""

import jax.numpy as jnp
from epgf.utils.mixture import mixture_cumulants


def test_single_component():
    """Mixture of single component equals the component itself."""
    mean_batch = jnp.array([[1.0, 2.0, 3.0]])
    cov_batch = jnp.array([[[1.0, 0.2, 0.1],
                            [0.2, 2.0, 0.3],
                            [0.1, 0.3, 3.0]]])

    mean, cov = mixture_cumulants(mean_batch, cov_batch)

    assert jnp.allclose(mean, mean_batch[0], atol=1e-10)
    assert jnp.allclose(cov, cov_batch[0], atol=1e-10)


def test_identical_components():
    """Mixture of identical components equals the component."""
    single_mean = jnp.array([1.0, 2.0])
    single_cov = jnp.array([[1.0, 0.5],
                            [0.5, 2.0]])

    mean_batch = jnp.stack([single_mean] * 5)
    cov_batch = jnp.stack([single_cov] * 5)

    mean, cov = mixture_cumulants(mean_batch, cov_batch)

    assert jnp.allclose(mean, single_mean, atol=1e-10)
    assert jnp.allclose(cov, single_cov, atol=1e-10)


def test_two_components_uniform_weights():
    """Two components with uniform weights - analytical solution."""
    # Component 1: mean = [0, 0], cov = I
    # Component 2: mean = [2, 0], cov = I
    mean_batch = jnp.array([[0.0, 0.0],
                            [2.0, 0.0]])
    cov_batch = jnp.stack([jnp.eye(2), jnp.eye(2)])

    mean, cov = mixture_cumulants(mean_batch, cov_batch)

    # Mixture mean: 0.5 * [0,0] + 0.5 * [2,0] = [1, 0]
    expected_mean = jnp.array([1.0, 0.0])

    # Within-component: 0.5 * I + 0.5 * I = I
    # Between-component: 0.5 * ([-1,0][-1,0]^T) + 0.5 * ([1,0][1,0]^T)
    #                  = 0.5 * [[1,0],[0,0]] + 0.5 * [[1,0],[0,0]] = [[1,0],[0,0]]
    # Total: I + [[1,0],[0,0]] = [[2,0],[0,1]]
    expected_cov = jnp.array([[2.0, 0.0],
                              [0.0, 1.0]])

    assert jnp.allclose(mean, expected_mean, atol=1e-10)
    assert jnp.allclose(cov, expected_cov, atol=1e-10)


def test_custom_weights():
    """Mixture with non-uniform weights."""
    mean_batch = jnp.array([[0.0],
                            [4.0]])
    cov_batch = jnp.array([[[1.0]],
                           [[1.0]]])
    weights = jnp.array([0.75, 0.25])

    mean, cov = mixture_cumulants(mean_batch, cov_batch, weights=weights)

    # Mixture mean: 0.75 * 0 + 0.25 * 4 = 1
    expected_mean = jnp.array([1.0])

    # Within: 0.75 * 1 + 0.25 * 1 = 1
    # Between: 0.75 * (0-1)^2 + 0.25 * (4-1)^2 = 0.75 * 1 + 0.25 * 9 = 3
    # Total: 1 + 3 = 4
    expected_cov = jnp.array([[4.0]])

    assert jnp.allclose(mean, expected_mean, atol=1e-10)
    assert jnp.allclose(cov, expected_cov, atol=1e-10)


def test_zero_covariance_components():
    """Components with zero covariance - all variance from between-component."""
    mean_batch = jnp.array([[0.0, 0.0],
                            [2.0, 4.0]])
    cov_batch = jnp.zeros((2, 2, 2))

    mean, cov = mixture_cumulants(mean_batch, cov_batch)

    # Mixture mean: [1, 2]
    expected_mean = jnp.array([1.0, 2.0])

    # Within: zeros
    # Between: 0.5 * [-1,-2][-1,-2]^T + 0.5 * [1,2][1,2]^T
    #        = 0.5 * [[1,2],[2,4]] + 0.5 * [[1,2],[2,4]] = [[1,2],[2,4]]
    expected_cov = jnp.array([[1.0, 2.0],
                              [2.0, 4.0]])

    assert jnp.allclose(mean, expected_mean, atol=1e-10)
    assert jnp.allclose(cov, expected_cov, atol=1e-10)
