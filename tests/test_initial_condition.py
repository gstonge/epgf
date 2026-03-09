"""
Tests for set_initial_condition function.

Tests verify that set_initial_condition produces identical results to
equivalent decorator-based initial conditions.
"""
import pytest
import jax.numpy as jnp
from epgf.model import EpiModel


@pytest.fixture
def base_model():
    """Create a minimal model without initial condition."""
    model = EpiModel(states=['latent', 'infectious'], num_categories=3)
    model.add_param('cluster_size', 5.0, param_type='infer')
    model.add_param('mu', 0.1, param_type='fixed')
    model.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
    model.add_transition('latent', 'infectious', 'mu')
    model.add_observable('new_infectious', jnp.array([1, 2]))
    return model


class TestDeterministicUniform:
    """Test deterministic distribution with uniform weights."""
    
    def test_single_state_all_categories(self, base_model):
        """set_initial_condition matches decorator for single state, all categories."""
        # Model with set_initial_condition
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['infectious'])
        
        # Model with decorator
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            return jnp.mean(x['infectious']) ** params['cluster_size']
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))
    
    def test_multiple_states(self, base_model):
        """set_initial_condition matches decorator for multiple states."""
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['latent', 'infectious'])
        
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            # Uniform over 2 states, 3 categories => 6 cells, each weight = 1/6
            xstack = jnp.stack([x['latent'], x['infectious']])
            return jnp.mean(xstack) ** params['cluster_size']
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))


class TestPoissonUniform:
    """Test Poisson distribution with uniform weights."""
    
    def test_single_state(self, base_model):
        """Poisson initial condition matches decorator."""
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['infectious'], dist='poisson')
        
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            return jnp.exp(params['cluster_size'] * (jnp.mean(x['infectious']) - 1))
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))


class TestCustomWeights:
    """Test with custom state and category weights."""
    
    def test_category_weights(self, base_model):
        """Custom category weights match decorator."""
        cat_weights = jnp.array([0.5, 0.3, 0.2])
        
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['infectious'], 
                                     category_weights=cat_weights)
        
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            cw = cat_weights / jnp.sum(cat_weights)
            return jnp.sum(cw * x['infectious']) ** params['cluster_size']
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))
    
    def test_state_and_category_weights(self, base_model):
        """Custom state and category weights match decorator."""
        state_weights = jnp.array([0.7, 0.3])
        cat_weights = jnp.array([0.5, 0.3, 0.2])
        
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['latent', 'infectious'],
                                     state_weights=state_weights,
                                     category_weights=cat_weights)
        
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            sw = state_weights / jnp.sum(state_weights)
            cw = cat_weights / jnp.sum(cat_weights)
            xstack = jnp.stack([x['latent'], x['infectious']])
            return jnp.sum(sw[:, None] * cw[None, :] * xstack) ** params['cluster_size']
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))


class TestSubsetCategories:
    """Test with subset of categories."""
    
    def test_subset_categories(self, base_model):
        """Subset of categories matches decorator."""
        categories = jnp.array([0, 2])  # Skip category 1
        
        model1 = base_model
        model1.set_initial_condition('cluster_size', ['infectious'], categories=categories)
        
        model2 = EpiModel(states=['latent', 'infectious'], num_categories=3)
        model2.add_param('cluster_size', 5.0, param_type='infer')
        model2.add_param('mu', 0.1, param_type='fixed')
        model2.add_param('contact_matrix', jnp.eye(3) * 0.1, param_type='fixed')
        model2.add_transition('latent', 'infectious', 'mu')
        model2.add_observable('new_infectious', jnp.array([1, 2]))
        
        @model2.initial_condition()
        def init(x, params):
            return jnp.mean(x['infectious'][categories]) ** params['cluster_size']
        
        infer_params = {'cluster_size': 5.0}
        assert jnp.allclose(model1.mean(infer_params), model2.mean(infer_params))
        assert jnp.allclose(model1.cov(infer_params), model2.cov(infer_params))


class TestValidation:
    """Test error handling."""
    
    def test_invalid_state(self, base_model):
        """Raises error for invalid state."""
        with pytest.raises(ValueError, match="not in original model states"):
            base_model.set_initial_condition('cluster_size', ['nonexistent'])
    
    def test_new_state_rejected(self, base_model):
        """Raises error for new_* states."""
        with pytest.raises(ValueError, match="not in original model states"):
            base_model.set_initial_condition('cluster_size', ['new_infectious'])
    
    def test_invalid_param(self, base_model):
        """Raises error for undefined parameter."""
        with pytest.raises(ValueError, match="not in model parameters"):
            base_model.set_initial_condition('undefined_param', ['infectious'])
    
    def test_invalid_dist(self, base_model):
        """Raises error for invalid distribution."""
        with pytest.raises(ValueError, match="must be 'deterministic' or 'poisson'"):
            base_model.set_initial_condition('cluster_size', ['infectious'], dist='invalid')
