"""
Tests for importation tracking via imp_<state> variables.

Tests verify:
1. imp_<state> variables are created only when mobility is first registered
2. The imp_<state> observable with default identity func correctly tracks
   infectious individuals at their destination after mobility

Physical setup (TestImportationCumulants):
  Two populations (city A = cat 0, city B = cat 1).
  n Poisson-distributed seeds in city A at t=0.
  Bidirectional mobility M = [[1-m, m],[m, 1-m]] at t=1.
  Two imp_infectious observables (one per category, identity func):
    each tracks infectious individuals that LAND in that category after mobility.

  Backward PGF trace (T=1):
    x["imp_infectious"] = [y[0], y[1]]          (obs applied at t=1)
    x["infectious"] = M @ [y[0], y[1]]
                    = [(1-m)·y[0] + m·y[1], m·y[0] + (1-m)·y[1]]
    pgf(z) = exp(n·((1-m)·z[0] + m·z[1] − 1))
    cgf(y) = n·((1-m)·exp(y[0]) + m·exp(y[1]) − 1)

  Mean:  [n·(1-m),  n·m]
  Var:   [n·(1-m),  n·m]
  Cov:   0  (Poisson seeds split independently)

  With imperfect detection q (func = lambda y, params: (1-q) + q*y):
    cgf(y) = n·q·((1-m)·exp(y[0]) + m·exp(y[1]) − 1)
    Mean:  [n·q·(1-m),  n·q·m]
"""
import pytest
import jax.numpy as jnp
from epgf.model import EpiModel


class TestImpStatesCreation:
    """imp_<state> variables are absent before mobility and created on first registration."""

    def test_absent_before_mobility(self):
        model = EpiModel(states=['latent', 'infectious'], num_categories=2)
        assert len(model.imp_states) == 0
        assert not any(s.startswith('imp_') for s in model.states)

    def test_created_on_first_mobility(self):
        model = EpiModel(states=['latent', 'infectious'], num_categories=2)
        model.add_param('M', jnp.eye(2), param_type='fixed')
        model.add_mobility('infectious', 'M')
        assert model.imp_states == {'imp_latent', 'imp_infectious'}
        assert model.imp_states.issubset(model.states)

    def test_not_duplicated_on_subsequent_mobility(self):
        model = EpiModel(states=['latent', 'infectious'], num_categories=2)
        model.add_param('M', jnp.eye(2), param_type='fixed')
        model.add_mobility('infectious', 'M')
        model.add_mobility('latent', 'M')
        assert model.imp_states == {'imp_latent', 'imp_infectious'}

    def test_imp_states_excluded_from_set_initial_condition(self):
        model = EpiModel(states=['infectious'], num_categories=2)
        model.add_param('M', jnp.eye(2), param_type='fixed')
        model.add_param('n', 5., param_type='fixed')
        model.add_mobility('infectious', 'M')
        with pytest.raises(ValueError, match="not in original model states"):
            model.set_initial_condition('n', ['imp_infectious'])


@pytest.fixture
def two_city_model():
    """
    Two-city model with Poisson(n) seeds in city A and bidirectional mobility.
    Two imp_infectious observables track arrivals in each city after mobility.
    No contagion: seeds flow through mobility only.
    """
    n, m = 20.0, 0.15
    model = EpiModel(states=['infectious'], num_categories=2)
    model.add_param('n', n, param_type='fixed')
    model.add_param('M', jnp.array([[1-m, m], [m, 1-m]]), param_type='fixed')
    model.add_mobility('infectious', 'M')
    # one observable per destination category (identity func = default)
    model.add_observable('imp_infectious', t_obs=[1], categories=[0])
    model.add_observable('imp_infectious', t_obs=[1], categories=[1])

    @model.initial_condition()
    def init(x, params):
        return jnp.exp(params['n'] * (x['infectious'][0] - 1))  # seeds in city A

    return model, n, m


class TestImportationCumulants:
    """Identity-func observables on imp_infectious recover expected mean and covariance."""

    def test_mean_city_a(self, two_city_model):
        model, n, m = two_city_model
        assert jnp.allclose(model.mean()[0], n * (1 - m), rtol=1e-4)

    def test_mean_city_b(self, two_city_model):
        model, n, m = two_city_model
        assert jnp.allclose(model.mean()[1], n * m, rtol=1e-4)

    def test_variance_city_a(self, two_city_model):
        model, n, m = two_city_model
        assert jnp.allclose(model.cov()[0, 0], n * (1 - m), rtol=1e-4)

    def test_variance_city_b(self, two_city_model):
        model, n, m = two_city_model
        assert jnp.allclose(model.cov()[1, 1], n * m, rtol=1e-4)

    def test_zero_covariance(self, two_city_model):
        """Poisson seeds split independently across cities: zero cross-covariance."""
        model, n, m = two_city_model
        assert jnp.allclose(model.cov()[0, 1], 0., atol=1e-5)


class TestImportationDetection:
    """
    Imperfect detection (prob q) scales mean by q but preserves zero cross-covariance.
    func = lambda y, params: (1 - q) + q * y
    """

    def test_mean_with_detection(self):
        n, m, q = 20.0, 0.15, 0.6
        model = EpiModel(states=['infectious'], num_categories=2)
        model.add_param('n', n, param_type='fixed')
        model.add_param('q', q, param_type='fixed')
        model.add_param('M', jnp.array([[1-m, m], [m, 1-m]]), param_type='fixed')
        model.add_mobility('infectious', 'M')
        model.add_observable('imp_infectious', t_obs=[1], categories=[0],
                             func=lambda y, params: (1 - params['q']) + params['q'] * y)
        model.add_observable('imp_infectious', t_obs=[1], categories=[1],
                             func=lambda y, params: (1 - params['q']) + params['q'] * y)

        @model.initial_condition()
        def init(x, params):
            return jnp.exp(params['n'] * (x['infectious'][0] - 1))

        assert jnp.allclose(model.mean()[0], n * q * (1 - m), rtol=1e-4)
        assert jnp.allclose(model.mean()[1], n * q * m, rtol=1e-4)
