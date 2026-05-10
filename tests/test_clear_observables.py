"""
Tests for EpiModel.clear_observables.

Tests verify:
1. State is reset (observables list empty, T back to default)
2. Re-adding observables after clearing matches a freshly-built equivalent model
3. Calling clear_observables twice is a no-op
"""
import pytest
import jax.numpy as jnp
from epgf.model import EpiModel


def _build_model():
    """Helper: build a minimal model with params, transition, and initial condition.
    Observables are NOT added so callers can register their own."""
    model = EpiModel(states=['latent', 'infectious'], num_categories=2)
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='fixed')
    model.add_param('contact_matrix', jnp.eye(2) * 0.1, param_type='fixed')
    model.add_transition('latent', 'infectious', 'mu')
    model.add_contagion('infectious', 'latent', 'beta', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious']) ** 2

    return model


@pytest.fixture
def model_with_observables():
    model = _build_model()
    model.add_observable('new_infectious', jnp.array([1, 2]))
    model.add_observable('new_infectious', jnp.array([3, 4, 5]))
    return model


def test_state_reset(model_with_observables):
    """clear_observables empties the observables list and resets T."""
    model = model_with_observables
    assert len(model.observables) == 2
    assert model.T == 5  # max of [1,2] and [3,4,5]

    model.clear_observables()

    assert model.observables == []
    assert model.T == 1


def test_re_add_after_clear_matches_fresh_model():
    """Clearing then re-adding observables yields the same cumulants as a fresh model."""
    # Fresh model
    model_fresh = _build_model()
    model_fresh.add_observable('new_infectious', jnp.array([2, 4, 6]))

    # Cleared-and-rebuilt model
    model_cleared = _build_model()
    model_cleared.add_observable('new_infectious', jnp.array([1, 2]))
    model_cleared.add_observable('new_infectious', jnp.array([3, 4, 5]))
    model_cleared.clear_observables()
    model_cleared.add_observable('new_infectious', jnp.array([2, 4, 6]))

    infer_params = model_fresh.get_infer_params_defaults()
    assert jnp.allclose(model_fresh.mean(infer_params), model_cleared.mean(infer_params))
    assert jnp.allclose(model_fresh.cov(infer_params), model_cleared.cov(infer_params))


def test_idempotent(model_with_observables):
    """Calling clear_observables twice in a row works without error."""
    model = model_with_observables
    model.clear_observables()
    model.clear_observables()
    assert model.observables == []
    assert model.T == 1
