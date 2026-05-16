"""
Tests for LogLikelihood's custom VJP and LogPosterior's ``data=ParamName`` slot.

Verify that:
- Legacy behavior (data not depending on infer_params) is preserved: value and
  gradient w.r.t. infer_params match a reference built from the raw surrogate
  functions composed in plain Python.
- Gradient w.r.t. the data argument (previously dropped via `None` cotangent)
  now matches reference.
- LogPosterior with ``data`` set to a ParamName (resolved against the merged
  ``fixed | infer | virtual`` dict) routes infer_params into the data slot and
  composes Route A (through mean/cov) and Route B (through data) correctly via
  chain rule.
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


def _reference_normal(model):
    def ref(infer_params, data):
        return normal_loglikelihood(model.mean(infer_params), model.cov(infer_params), data)
    return ref


def _reference_lognormal(model, translation=-0.5):
    def ref(infer_params, data):
        return lognormal_loglikelihood(
            model.mean(infer_params), model.cov(infer_params), data, translation
        )
    return ref


def _assert_dict_allclose(d_actual, d_expected, rtol=1e-5, atol=1e-6):
    assert set(d_actual.keys()) == set(d_expected.keys())
    for k in d_actual:
        assert jnp.allclose(d_actual[k], d_expected[k], rtol=rtol, atol=atol), (
            f"mismatch at key {k!r}: {d_actual[k]} vs {d_expected[k]}"
        )


class TestLogLikelihoodLegacy:
    """A1-A3: existing custom-VJP behavior (data is fixed)."""

    def test_value_normal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        ll = loglik(infer_params, sample_data)
        ll_ref = _reference_normal(simple_model)(infer_params, sample_data)
        assert jnp.allclose(ll, ll_ref, rtol=1e-6)

    def test_grad_infer_params_normal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        g_vjp = jax.grad(loglik, argnums=0)(infer_params, sample_data)
        g_ref = jax.grad(_reference_normal(simple_model), argnums=0)(infer_params, sample_data)
        _assert_dict_allclose(g_vjp, g_ref)

    def test_grad_infer_params_lognormal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, surrogate='lognormal')
        infer_params = simple_model.get_infer_params_defaults()
        g_vjp = jax.grad(loglik, argnums=0)(infer_params, sample_data)
        g_ref = jax.grad(_reference_lognormal(simple_model), argnums=0)(infer_params, sample_data)
        _assert_dict_allclose(g_vjp, g_ref)


class TestDataCotangent:
    """B1-B2: gradient w.r.t. the data slot (previously dropped)."""

    def test_grad_data_normal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        g_vjp = jax.grad(loglik, argnums=1)(infer_params, sample_data)
        g_ref = jax.grad(_reference_normal(simple_model), argnums=1)(infer_params, sample_data)
        assert jnp.allclose(g_vjp, g_ref, rtol=1e-5, atol=1e-6)

    def test_grad_data_lognormal(self, simple_model, sample_data):
        loglik = LogLikelihood(simple_model, surrogate='lognormal')
        infer_params = simple_model.get_infer_params_defaults()
        g_vjp = jax.grad(loglik, argnums=1)(infer_params, sample_data)
        g_ref = jax.grad(_reference_lognormal(simple_model), argnums=1)(infer_params, sample_data)
        assert jnp.allclose(g_vjp, g_ref, rtol=1e-5, atol=1e-6)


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


class TestLogPosteriorDataParam:
    """C1-C3: LogPosterior with ``data`` as a ParamName resolved against the
    merged params dict (replaces the old ``data_transform`` callback)."""

    def test_data_param_identity_value_and_grad(self, simple_model, sample_data):
        """Passing a virtual param that just echoes a fixed array matches the
        plain-array path in both value and gradient."""
        model = _model_with_spliced_data(sample_data, lambda params, d: d)
        loglik = LogLikelihood(model, surrogate='normal')
        infer_params = model.get_infer_params_defaults()

        lp_array = LogPosterior(model, sample_data, loglik)
        lp_param = LogPosterior(model, 'spliced_data', loglik)

        assert jnp.allclose(lp_array(infer_params), lp_param(infer_params), rtol=1e-6)
        _assert_dict_allclose(jax.grad(lp_array)(infer_params), jax.grad(lp_param)(infer_params))

    def test_param_to_data_routing_normal(self, sample_data):
        """Splice `log_mu` into data[1]: log_mu now reaches the likelihood via
        both Route A (through mean_fn/cov_fn) and Route B (through the data slot
        via a virtual param). Gradient w.r.t. log_mu must equal the sum of both
        routes."""
        def splice(params, d):
            return d.at[1].set(params['log_mu'])

        model = _model_with_spliced_data(sample_data, splice)
        loglik = LogLikelihood(model, surrogate='normal')
        logpost = LogPosterior(model, 'spliced_data', loglik)

        fixed = model.get_fixed_params()
        virtual = model.virtual_params_resolver

        def ref(infer_params, data):
            params = fixed | infer_params | virtual(infer_params)
            d_eff = splice(params, data)
            return normal_loglikelihood(
                model.mean(infer_params),
                model.cov(infer_params),
                d_eff,
            )

        infer_params = model.get_infer_params_defaults()
        g_vjp = jax.grad(logpost)(infer_params)
        g_ref = jax.grad(ref, argnums=0)(infer_params, sample_data)
        _assert_dict_allclose(g_vjp, g_ref)

    def test_param_to_data_routing_lognormal(self, sample_data):
        # Add a small positive offset driven by log_mu so the data stays
        # above the lognormal translation (-0.5).
        def splice(params, d):
            return d + jnp.array([0.0, params['log_mu']])

        model = _model_with_spliced_data(sample_data, splice)
        loglik = LogLikelihood(model, surrogate='lognormal')
        logpost = LogPosterior(model, 'spliced_data', loglik)

        fixed = model.get_fixed_params()
        virtual = model.virtual_params_resolver

        def ref(infer_params, data):
            params = fixed | infer_params | virtual(infer_params)
            d_eff = splice(params, data)
            return lognormal_loglikelihood(
                model.mean(infer_params),
                model.cov(infer_params),
                d_eff,
            )

        infer_params = model.get_infer_params_defaults()
        g_vjp = jax.grad(logpost)(infer_params)
        g_ref = jax.grad(ref, argnums=0)(infer_params, sample_data)
        _assert_dict_allclose(g_vjp, g_ref)
