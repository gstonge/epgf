"""Tests for ``Model.resolve_virtual_params``."""
import jax.numpy as jnp
import pytest

from epgf.model import EpiModel


@pytest.fixture
def model_with_transforms_and_virtuals():
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta', 0.5, param_type='infer', transform='log')
    model.add_param('p', 0.3, param_type='infer', transform='logit')
    model.add_param('R0_baseline', 1.2, param_type='infer')
    model.add_param('gamma', 0.1, param_type='fixed')
    model.add_param('contact_matrix', jnp.array([[1.0]]), param_type='fixed')

    @model.virtual_param()
    def R0(params):
        return params['beta'] / params['gamma']

    model.add_transition('infectious', 'recovered', 'gamma')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')
    return model


def test_scalar_samples_auto_virtuals(model_with_transforms_and_virtuals):
    model = model_with_transforms_and_virtuals
    samples = {
        'log_beta': jnp.log(0.4),
        'logit_p': jnp.log(0.2 / 0.8),
        'R0_baseline': jnp.array(1.5),
    }
    virtuals = model.resolve_virtual_params(samples)
    assert jnp.allclose(virtuals['beta'], 0.4, rtol=1e-6)
    assert jnp.allclose(virtuals['p'], 0.2, rtol=1e-6)
    assert jnp.allclose(virtuals['R0'], 0.4 / 0.1, rtol=1e-6)
    assert 'R0_baseline' not in virtuals  # untransformed infer is not a virtual
    assert 'gamma' not in virtuals  # fixed params aren't virtuals


def test_batched_samples_broadcast(model_with_transforms_and_virtuals):
    """Mirrors the post-HMC use case: leading sample axis on every leaf."""
    model = model_with_transforms_and_virtuals
    log_beta = jnp.array([jnp.log(0.4), jnp.log(0.5), jnp.log(0.6)])
    logit_p = jnp.log(jnp.array([0.2, 0.25, 0.3]) / (1 - jnp.array([0.2, 0.25, 0.3])))
    samples = {
        'log_beta': log_beta,
        'logit_p': logit_p,
        'R0_baseline': jnp.array([1.5, 1.6, 1.7]),
    }
    virtuals = model.resolve_virtual_params(samples)
    assert virtuals['beta'].shape == (3,)
    assert virtuals['p'].shape == (3,)
    assert virtuals['R0'].shape == (3,)
    assert jnp.allclose(virtuals['beta'], jnp.array([0.4, 0.5, 0.6]), rtol=1e-5)
    assert jnp.allclose(virtuals['R0'], jnp.array([0.4, 0.5, 0.6]) / 0.1, rtol=1e-5)


def test_user_virtual_can_read_auto_virtual(model_with_transforms_and_virtuals):
    """R0 = beta / gamma reads 'beta' (auto-virtual from log_beta transform),
    not 'log_beta'. Confirms downstream virtuals see earlier resolved values."""
    model = model_with_transforms_and_virtuals
    samples = {'log_beta': jnp.log(0.2), 'logit_p': jnp.array(0.0),
               'R0_baseline': jnp.array(1.0)}
    virtuals = model.resolve_virtual_params(samples)
    assert jnp.allclose(virtuals['R0'], 0.2 / 0.1, rtol=1e-6)


def test_user_virtual_with_concat_on_batched_samples():
    """User virtual using jnp.concatenate is not broadcast-friendly across a
    batch axis; resolve_virtual_params must vmap to make this work on samples."""
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('rate', 0.1, param_type='infer', transform='log')
    model.add_param('contact_matrix', jnp.array([[1.0]]), param_type='fixed')
    model.add_transition('infectious', 'recovered', 'rate')

    fixed_arr = jnp.array([1.0, 2.0, 3.0])

    @model.virtual_param()
    def concated(params):
        return jnp.concatenate((fixed_arr, params['rate'].reshape(-1)))

    num_samples = 5
    samples = {'log_rate': jnp.linspace(-1.0, 1.0, num_samples)}
    virtuals = model.resolve_virtual_params(samples)
    assert virtuals['concated'].shape == (num_samples, 4)
    # Per-sample: concat of [1, 2, 3] with the (1,)-shaped rate value.
    expected = jnp.stack([
        jnp.concatenate((fixed_arr, jnp.array([jnp.exp(s)])))
        for s in samples['log_rate']
    ])
    assert jnp.allclose(virtuals['concated'], expected, rtol=1e-5)
