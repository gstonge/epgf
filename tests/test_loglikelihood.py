"""
Tests for LogLikelihood and LogPosterior under the variant-b API.

LogLikelihood now returns a single-argument callable ``f(params) -> scalar``
matching the density factory contract; the variate (data) is captured at
factory time and may be a fixed array or a ParamName resolved against the
merged params dict.

Verify that:
- Value and gradient match a plain-Python reference built from the raw
  surrogate functions composed with model.mean / model.cov.
- ``variate=ParamName`` routes through the merged dict correctly, and the
  dual-route gradient (variate refers to a virtual param that depends on
  infer_params) composes Route A (through mean/cov) and Route B (through the
  data slot) via the chain rule.
"""
import pytest
import jax
import jax.numpy as jnp

from epgf.model import EpiModel
from epgf.model.likelihood import LogLikelihood
from epgf.model.surrogate import normal_loglikelihood, lognormal_loglikelihood
from epgf.inference.posterior import LogPosterior


@pytest.fixture
def simple_model():
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='infer', transform='log')
    model.add_param('contact_matrix', jnp.array([[0.1]]), param_type='fixed')
    model.add_transition('infectious', 'recovered', 'mu')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious']) ** 2

    model.add_observable('new_infectious', jnp.array([1]))
    model.add_observable('new_infectious', jnp.array([2]))
    return model


@pytest.fixture
def sample_data():
    return jnp.array([1.5, 2.5])


def _merge(model, infer):
    return model.get_fixed_params() | infer | model.virtual_params_resolver(infer)


def _reference_normal(model):
    def ref(infer, data):
        return normal_loglikelihood(model.mean(infer), model.cov(infer), data)
    return ref


def _reference_lognormal(model, translation=-0.5):
    def ref(infer, data):
        return lognormal_loglikelihood(
            model.mean(infer), model.cov(infer), data, translation
        )
    return ref


def _assert_dict_allclose(d_actual, d_expected, rtol=1e-5, atol=1e-6):
    assert set(d_actual.keys()) == set(d_expected.keys())
    for k in d_actual:
        assert jnp.allclose(d_actual[k], d_expected[k], rtol=rtol, atol=atol), (
            f"mismatch at key {k!r}: {d_actual[k]} vs {d_expected[k]}"
        )


class TestLogLikelihoodValueGrad:
    """LogLikelihood with a fixed-array variate matches the reference in both
    value and gradient."""

    def test_value_normal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, variate=sample_data, surrogate='normal')
        infer = simple_model.get_infer_params_defaults()
        ll = loglik(_merge(simple_model, infer))
        ll_ref = _reference_normal(simple_model)(infer, sample_data)
        assert jnp.allclose(ll, ll_ref, rtol=1e-6)

    def test_value_lognormal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, variate=sample_data, surrogate='lognormal')
        infer = simple_model.get_infer_params_defaults()
        ll = loglik(_merge(simple_model, infer))
        ll_ref = _reference_lognormal(simple_model)(infer, sample_data)
        assert jnp.allclose(ll, ll_ref, rtol=1e-6)

    def test_grad_infer_normal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, variate=sample_data, surrogate='normal')

        def fn(infer):
            return loglik(_merge(simple_model, infer))

        infer = simple_model.get_infer_params_defaults()
        g_ad = jax.grad(fn)(infer)
        g_ref = jax.grad(_reference_normal(simple_model), argnums=0)(infer, sample_data)
        _assert_dict_allclose(g_ad, g_ref)

    def test_grad_infer_lognormal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, variate=sample_data, surrogate='lognormal')

        def fn(infer):
            return loglik(_merge(simple_model, infer))

        infer = simple_model.get_infer_params_defaults()
        g_ad = jax.grad(fn)(infer)
        g_ref = jax.grad(_reference_lognormal(simple_model), argnums=0)(infer, sample_data)
        _assert_dict_allclose(g_ad, g_ref)


def _model_with_spliced_data(base_data, splice_expr):
    """Build a model identical to ``simple_model`` plus a virtual param
    ``spliced_data`` that depends on the inferable params via ``splice_expr``.

    ``splice_expr(params, base_data) -> array`` produces the effective data
    array; it is closed over by the virtual param function.
    """
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='infer', transform='log')
    model.add_param('contact_matrix', jnp.array([[0.1]]), param_type='fixed')
    model.add_transition('infectious', 'recovered', 'mu')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious']) ** 2

    model.add_observable('new_infectious', jnp.array([1]))
    model.add_observable('new_infectious', jnp.array([2]))

    @model.virtual_param()
    def spliced_data(params):
        return splice_expr(params, base_data)

    return model


class TestLogLikelihoodVariateAsParam:
    """LogLikelihood with ``variate=ParamName``: the data is resolved against
    the merged params dict at call time. When the referenced param is a
    virtual that depends on infer_params, the dual-route gradient (via mean/cov
    and via the data slot) must compose correctly."""

    def test_variate_param_identity_value_and_grad(self, simple_model, sample_data):
        """A virtual param that echoes a fixed array matches the plain-array
        path in both value and gradient."""
        model = _model_with_spliced_data(sample_data, lambda params, d: d)
        infer = model.get_infer_params_defaults()

        loglik_array = LogLikelihood(model, variate=sample_data, surrogate='normal')
        loglik_param = LogLikelihood(model, variate='spliced_data', surrogate='normal')
        lp_array = LogPosterior(model, loglik_array)
        lp_param = LogPosterior(model, loglik_param)

        assert jnp.allclose(lp_array(infer), lp_param(infer), rtol=1e-6)
        _assert_dict_allclose(jax.grad(lp_array)(infer), jax.grad(lp_param)(infer))

    def test_param_to_data_routing_normal(self, sample_data):
        """Splice `log_mu` into data[1]: log_mu reaches the likelihood via
        Route A (through mean/cov) and Route B (through the data slot via the
        spliced virtual). Gradient w.r.t. log_mu must equal the sum of both
        routes."""
        def splice(params, d):
            return d.at[1].set(params['log_mu'])

        model = _model_with_spliced_data(sample_data, splice)
        loglik = LogLikelihood(model, variate='spliced_data', surrogate='normal')
        logpost = LogPosterior(model, loglik)

        def ref(infer, data):
            params = _merge(model, infer)
            d_eff = splice(params, data)
            return normal_loglikelihood(
                model.mean(infer), model.cov(infer), d_eff,
            )

        infer = model.get_infer_params_defaults()
        g_ad = jax.grad(logpost)(infer)
        g_ref = jax.grad(ref, argnums=0)(infer, sample_data)
        _assert_dict_allclose(g_ad, g_ref)

    def test_param_to_data_routing_lognormal(self, sample_data):
        # Add a small positive offset driven by log_mu so the data stays
        # above the lognormal translation (-0.5).
        def splice(params, d):
            return d + jnp.array([0.0, params['log_mu']])

        model = _model_with_spliced_data(sample_data, splice)
        loglik = LogLikelihood(model, variate='spliced_data', surrogate='lognormal')
        logpost = LogPosterior(model, loglik)

        def ref(infer, data):
            params = _merge(model, infer)
            d_eff = splice(params, data)
            return lognormal_loglikelihood(
                model.mean(infer), model.cov(infer), d_eff,
            )

        infer = model.get_infer_params_defaults()
        g_ad = jax.grad(logpost)(infer)
        g_ref = jax.grad(ref, argnums=0)(infer, sample_data)
        _assert_dict_allclose(g_ad, g_ref)
