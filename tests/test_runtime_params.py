"""Tests for the ``runtime`` param type.

Runtime parameters are user-overridable knobs threaded through every
compiled function as an optional kwarg. They are not subject to inference;
the default is a snapshot of ``model.runtime_params`` captured at compile
time, and callers pass ``runtime_params={...}`` to override.
"""
import pytest
import jax
import jax.numpy as jnp

from epgf.model import EpiModel
from epgf.model.likelihood import LogLikelihood
from epgf.model.predict import Predict
from epgf.inference.posterior import LogPosterior
from epgf.inference.density import NormalLogDensity
from epgf.inference.sampling import hmc_sampling
from epgf.inference.point_estimate import map_estimate


def _build_model(scale_value=1.0):
    """Toy SIR model where ``scale`` is a runtime knob that modifies the
    contact matrix used in the contagion process. Feeds into the dynamics
    so mean/cov respond to the override."""
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='infer', transform='log')
    model.add_param('contact_matrix_base', jnp.array([[0.1]]), param_type='fixed')
    model.add_param('scale', scale_value, param_type='runtime')

    @model.virtual_param()
    def contact_matrix(params):
        return params['contact_matrix_base'] * params['scale']

    model.add_transition('infectious', 'recovered', 'mu')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious']) ** 2

    model.add_observable('new_infectious', jnp.array([1]))
    model.add_observable('new_infectious', jnp.array([2]))
    return model


def test_runtime_registration():
    model = _build_model(scale_value=1.5)
    assert 'scale' in model.runtime_params
    assert 'scale' in model.param_names
    assert jnp.allclose(model.runtime_params['scale'], 1.5)
    assert model.get_runtime_params() == {'scale': 1.5}


def test_runtime_rejects_transform():
    model = EpiModel(states=['I'], num_categories=1)
    with pytest.raises(ValueError, match="transform can only be used with param_type='infer'"):
        model.add_param('scale', 1.0, param_type='runtime', transform='log')


def test_runtime_unknown_param_type_message():
    model = EpiModel(states=['I'], num_categories=1)
    with pytest.raises(ValueError, match="'fixed', 'infer', or 'runtime'"):
        model.add_param('foo', 1.0, param_type='bogus')


def test_pgf_uses_snapshot_default():
    model = _build_model(scale_value=1.0)
    y = jnp.zeros(2)
    expected = model.pgf(y, runtime_params={'scale': 1.0})
    default = model.pgf(y)
    assert jnp.allclose(default, expected)


def test_pgf_override_changes_output():
    model = _build_model(scale_value=1.0)
    y = jnp.array([0.5, 0.5])
    a = model.pgf(y, runtime_params={'scale': jnp.array(1.0)})
    b = model.pgf(y, runtime_params={'scale': jnp.array(2.0)})
    assert not jnp.allclose(a, b)


def test_cgf_override_changes_output():
    model = _build_model(scale_value=1.0)
    y = jnp.array([0.5, 0.5])
    a = model.cgf(y, runtime_params={'scale': jnp.array(1.0)})
    b = model.cgf(y, runtime_params={'scale': jnp.array(3.0)})
    assert not jnp.allclose(a, b)


def test_mean_changes_with_runtime_override():
    model = _build_model()
    m_default = model.mean()
    m_override = model.mean(runtime_params={'scale': jnp.array(2.0)})
    assert m_default.shape == m_override.shape
    assert not jnp.allclose(m_default, m_override)


def test_virtual_param_depends_on_runtime():
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta_base', 0.5, param_type='infer')
    model.add_param('intervention', 1.0, param_type='runtime')

    @model.virtual_param()
    def beta_eff(params):
        return params['beta_base'] * params['intervention']

    virt = model.virtual_params_resolver(
        {'beta_base': jnp.array(0.5)},
        runtime_params={'intervention': jnp.array(0.7)},
    )
    assert jnp.allclose(virt['beta_eff'], 0.5 * 0.7)


def test_resolve_virtual_params_uses_runtime_default():
    """Public resolve_virtual_params honors model.runtime_params when not passed."""
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta_base', 0.5, param_type='infer')
    model.add_param('intervention', 0.4, param_type='runtime')

    @model.virtual_param()
    def beta_eff(params):
        return params['beta_base'] * params['intervention']

    virt = model.resolve_virtual_params({'beta_base': jnp.array(0.5)})
    assert jnp.allclose(virt['beta_eff'], 0.5 * 0.4)


def test_loglikelihood_propagates_runtime():
    model = _build_model(scale_value=1.0)
    data = jnp.array([1.5, 2.5])
    loglik = LogLikelihood(model, variate=data, surrogate='normal')

    infer = model.get_infer_params_defaults()
    fixed = model.get_fixed_params()
    runtime_a = {'scale': jnp.array(1.0)}
    runtime_b = {'scale': jnp.array(2.0)}
    virt_a = model.virtual_params_resolver(infer, runtime_a)
    virt_b = model.virtual_params_resolver(infer, runtime_b)
    ll_a = loglik(fixed | infer | runtime_a | virt_a)
    ll_b = loglik(fixed | infer | runtime_b | virt_b)
    assert not jnp.allclose(ll_a, ll_b)


def test_logposterior_runtime_override():
    model = _build_model(scale_value=1.0)
    data = jnp.array([1.5, 2.5])
    loglik = LogLikelihood(model, variate=data, surrogate='normal')
    prior_beta = NormalLogDensity('log_beta', mean=0.0, std=1.0)
    prior_mu = NormalLogDensity('log_mu', mean=0.0, std=1.0)
    logpost = LogPosterior(model, loglik, prior_beta, prior_mu)

    infer = model.get_infer_params_defaults()
    lp_default = logpost(infer)
    lp_same = logpost(infer, runtime_params={'scale': jnp.array(1.0)})
    lp_diff = logpost(infer, runtime_params={'scale': jnp.array(2.0)})

    assert jnp.allclose(lp_default, lp_same)
    assert not jnp.allclose(lp_default, lp_diff)


def test_logposterior_grad_only_through_infer():
    """Gradient w.r.t. infer_params remains well-defined when runtime is passed."""
    model = _build_model(scale_value=1.0)
    data = jnp.array([1.5, 2.5])
    loglik = LogLikelihood(model, variate=data, surrogate='normal')
    prior_beta = NormalLogDensity('log_beta', mean=0.0, std=1.0)
    prior_mu = NormalLogDensity('log_mu', mean=0.0, std=1.0)
    logpost = LogPosterior(model, loglik, prior_beta, prior_mu)

    infer = model.get_infer_params_defaults()
    g = jax.grad(lambda ip: logpost(ip, runtime_params={'scale': jnp.array(2.0)}))(infer)
    assert set(g.keys()) == set(infer.keys())
    for v in g.values():
        assert jnp.all(jnp.isfinite(v))


def test_predict_runtime_override():
    model = _build_model(scale_value=1.0)
    predict = Predict(model, surrogate='normal')

    m_default, _ = predict.conditional_cumulants()
    m_override, _ = predict.conditional_cumulants(runtime_params={'scale': jnp.array(2.0)})
    assert m_default.shape == m_override.shape
    assert not jnp.allclose(m_default, m_override)


def test_hmc_sampling_accepts_runtime_params():
    """hmc_sampling binds runtime_params to logposterior; chains differ between scenarios."""
    model = _build_model(scale_value=1.0)
    data = jnp.array([1.5, 2.5])
    loglik = LogLikelihood(model, variate=data, surrogate='normal')
    prior_beta = NormalLogDensity('log_beta', mean=0.0, std=1.0)
    prior_mu = NormalLogDensity('log_mu', mean=0.0, std=1.0)
    logpost = LogPosterior(model, loglik, prior_beta, prior_mu)
    infer_init = model.get_infer_params_defaults()

    samples_a, _ = hmc_sampling(logpost, infer_init,
                                warmup_steps=20, num_samples=20, seed=0, verbose=False,
                                runtime_params={'scale': jnp.array(1.0)})
    samples_b, _ = hmc_sampling(logpost, infer_init,
                                warmup_steps=20, num_samples=20, seed=0, verbose=False,
                                runtime_params={'scale': jnp.array(3.0)})
    # Same seed + different runtime should produce different posterior samples
    assert not jnp.allclose(samples_a['log_beta'], samples_b['log_beta'])


def test_map_estimate_accepts_runtime_params():
    """map_estimate binds runtime_params to posterior_fn; optima differ between scenarios."""
    model = _build_model(scale_value=1.0)
    data = jnp.array([1.5, 2.5])
    loglik = LogLikelihood(model, variate=data, surrogate='normal')
    prior_beta = NormalLogDensity('log_beta', mean=0.0, std=1.0)
    prior_mu = NormalLogDensity('log_mu', mean=0.0, std=1.0)
    logpost = LogPosterior(model, loglik, prior_beta, prior_mu)
    infer_init = model.get_infer_params_defaults()

    x_a = map_estimate(logpost, infer_init, max_iter=50,
                       runtime_params={'scale': jnp.array(1.0)})
    x_b = map_estimate(logpost, infer_init, max_iter=50,
                       runtime_params={'scale': jnp.array(3.0)})
    assert not jnp.allclose(x_a['log_beta'], x_b['log_beta'])


def test_summary_includes_runtime():
    model = _build_model(scale_value=0.7)
    summary = model.summary()
    assert 'Runtime Parameters' in summary
    assert 'scale' in summary
