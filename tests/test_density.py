"""
Tests for log-density function factories.

Tests verify:
1. Each density returns correct values for scalar and array variates
2. Matern 3/2 GP handles 1D, 2D scalar params, and 2D array params
"""
import jax
import jax.numpy as jnp
from epgf.inference.density import (
    NormalLogDensity,
    LaplaceLogDensity,
    LogGammaLogDensity,
    Matern3halfLogDensity,
)


class TestNormalLogDensity:
    """Tests for normal log-density factory."""

    def test_scalar(self):
        """Scalar variate with scalar mean and std."""
        mean = 1.0
        std = 2.0
        x = 0.5
        logdensity = NormalLogDensity('x', mean=mean, std=std)
        params = {'x': x}

        result = logdensity(params)
        expected = -0.5 * jnp.log(2 * jnp.pi) - jnp.log(std) - 0.5 * ((x - mean) / std)**2
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_array(self):
        """Array variate with array mean and std."""
        mean = jnp.array([1.0, 2.0, 3.0])
        std = jnp.array([0.5, 1.0, 1.5])
        x = jnp.array([0.8, 2.5, 2.7])
        logdensity = NormalLogDensity('x', mean=mean, std=std)
        params = {'x': x}

        result = logdensity(params)
        expected = jnp.sum(
            -0.5 * jnp.log(2 * jnp.pi) - jnp.log(std) - 0.5 * ((x - mean) / std)**2
        )
        assert jnp.allclose(result, expected, rtol=1e-6)


class TestLaplaceLogDensity:
    """Tests for Laplace log-density factory."""

    def test_scalar(self):
        """Scalar variate with scalar loc and scale."""
        loc = 0.0
        scale = 1.5
        x = 0.7
        logdensity = LaplaceLogDensity('x', loc=loc, scale=scale)
        params = {'x': x}

        result = logdensity(params)
        expected = -jnp.log(2 * scale) - jnp.abs(x - loc) / scale
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_array(self):
        """Array variate with array loc and scale."""
        loc = jnp.array([0.0, 1.0, -1.0])
        scale = jnp.array([0.5, 1.0, 2.0])
        x = jnp.array([0.3, 0.8, -0.5])
        logdensity = LaplaceLogDensity('x', loc=loc, scale=scale)
        params = {'x': x}

        result = logdensity(params)
        expected = jnp.sum(-jnp.log(2 * scale) - jnp.abs(x - loc) / scale)
        assert jnp.allclose(result, expected, rtol=1e-6)


class TestLogGammaLogDensity:
    """Tests for log-gamma log-density factory."""

    def test_scalar(self):
        """Scalar variate with scalar shape and scale."""
        shape = 2.0
        scale = 0.5
        x = 0.3
        logdensity = LogGammaLogDensity('x', shape=shape, scale=scale)
        params = {'x': x}

        result = logdensity(params)
        expected = (
            -jax.scipy.special.gammaln(shape) - shape * jnp.log(scale)
            + shape * x - jnp.exp(x) / scale
        )
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_array(self):
        """Array variate with array shape and scale."""
        shape = jnp.array([2.0, 3.0, 1.5])
        scale = jnp.array([0.5, 1.0, 0.3])
        x = jnp.array([0.3, -0.2, 0.1])
        logdensity = LogGammaLogDensity('x', shape=shape, scale=scale)
        params = {'x': x}

        result = logdensity(params)
        expected = jnp.sum(
            -jax.scipy.special.gammaln(shape) - shape * jnp.log(scale)
            + shape * x - jnp.exp(x) / scale
        )
        assert jnp.allclose(result, expected, rtol=1e-6)


class TestMatern3halfLogDensity:
    """Tests for Matern 3/2 GP log-density factory."""

    def _manual_matern_logdensity(self, x, mean, ls, mag, size):
        """Reference implementation for a single 1D GP."""
        t = jnp.arange(size)
        tmat1, tmat2 = jnp.meshgrid(t, t)
        d = jnp.abs(tmat1 - tmat2)
        a = jnp.sqrt(3.)
        cov = mag**2 * (1 + a * d / ls) * jnp.exp(-a * d / ls) + 1e-6 * jnp.eye(size)
        v = x - mean
        _, logdet = jnp.linalg.slogdet(cov)
        return (
            -size * jnp.log(2 * jnp.pi) / 2
            - logdet / 2
            - jnp.dot(v, jnp.linalg.solve(cov, v)) / 2
        )

    def test_1d_scalar_params(self):
        """1D variate (size,) with scalar mean, length_scale, magnitude."""
        size = 8
        mean = 0.5
        ls = 2.0
        mag = 0.3
        x = jnp.linspace(0.1, 0.9, size)
        logdensity = Matern3halfLogDensity('x', mean=mean, length_scale=ls,
                                           magnitude=mag, size=size)
        params = {'x': x}

        result = logdensity(params)
        expected = self._manual_matern_logdensity(x, mean, ls, mag, size)
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_2d_scalar_params(self):
        """2D variate (size, n_cat) with scalar params — optimized batched path.
        Compare against sum of n_cat independent 1D GPs."""
        size = 8
        n_cat = 4
        mean = 0.5
        ls = 2.0
        mag = 0.3
        x = jnp.linspace(0.1, 0.9, size * n_cat).reshape(size, n_cat)
        logdensity = Matern3halfLogDensity('x', mean=mean, length_scale=ls,
                                           magnitude=mag, size=size)
        params = {'x': x}

        result = logdensity(params)
        expected = sum(
            self._manual_matern_logdensity(x[:, i], mean, ls, mag, size)
            for i in range(n_cat)
        )
        assert jnp.allclose(result, expected, rtol=1e-6)

    def test_2d_array_params(self):
        """2D variate (size, n_cat) with per-category length_scale and magnitude.
        Compare against sum of n_cat independent 1D GPs."""
        size = 8
        n_cat = 3
        mean = 0.5
        ls = jnp.array([1.5, 2.0, 3.0])
        mag = jnp.array([0.2, 0.4, 0.1])
        x = jnp.linspace(0.1, 0.9, size * n_cat).reshape(size, n_cat)
        logdensity = Matern3halfLogDensity('x', mean=mean, length_scale=ls,
                                           magnitude=mag, size=size)
        params = {'x': x}

        result = logdensity(params)
        expected = sum(
            self._manual_matern_logdensity(x[:, i], mean, ls[i], mag[i], size)
            for i in range(n_cat)
        )
        assert jnp.allclose(result, expected, rtol=1e-6)
