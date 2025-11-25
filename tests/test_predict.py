"""
Tests for prediction module.

Tests verify:
1. Quantiles match direct surrogate function calls
2. Conditional cumulants match direct surrogate function calls
3. vmap compatibility over multiple infer_params
4. Error cases (invalid surrogate, invalid data)
5. Edge cases (single observation, default parameters)
"""
import pytest
import jax
import jax.numpy as jnp
from epgf.model import EpiModel, Predict
from epgf.model.surrogate import (
    normal_quantiles, lognormal_quantiles,
    normal_conditional_cumulants, lognormal_conditional_cumulants,
    extract_lognormal_params
)


@pytest.fixture
def simple_model():
    """Create minimal model with 2 observables (infectious at 2 time points)."""
    model = EpiModel(states=['infectious', 'recovered'], num_categories=1)

    # Add minimal parameters
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='fixed')
    model.add_param('contact_matrix', jnp.array([[0.1]]), param_type='fixed')

    # Add transition and contagion
    model.add_transition('infectious', 'recovered', 'mu')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')

    # Set simple initial condition
    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious'])**2

    # Add 2 observables at time points 1 and 2
    model.add_observable('new_infectious', jnp.array([1]))
    model.add_observable('new_infectious', jnp.array([2]))

    return model


class TestNormalSurrogate:
    """Tests for normal surrogate."""
    
    def test_unconditional_quantiles(self, simple_model):
        """Test unconditional quantiles match direct function call."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        
        # Get quantiles from predictor
        q_vals = [0.05, 0.5, 0.95]
        pred_quantiles = predict.quantiles(q=q_vals, infer_params=infer_params)
        
        # Get quantiles directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        std = jnp.sqrt(jnp.diag(cov))
        direct_quantiles = normal_quantiles(q_vals, mean, std)
        
        assert jnp.allclose(pred_quantiles, direct_quantiles)
    
    def test_conditional_quantiles(self, simple_model):
        """Test conditional quantiles match direct function call."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        data = jnp.array([1.5])  # First observation
        
        # Get conditional quantiles from predictor
        q_vals = [0.25, 0.75]
        pred_quantiles = predict.quantiles(q=q_vals, infer_params=infer_params, data=data)
        
        # Get conditional quantiles directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        cond_mean, cond_cov = normal_conditional_cumulants(mean, cov, data)
        std = jnp.sqrt(jnp.diag(cond_cov))
        direct_quantiles = normal_quantiles(q_vals, cond_mean, std)
        
        assert jnp.allclose(pred_quantiles, direct_quantiles)
    
    def test_conditional_cumulants(self, simple_model):
        """Test conditional_cumulants matches direct function call."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        data = jnp.array([2.0])
        
        # Get from predictor
        pred_mean, pred_cov = predict.conditional_cumulants(infer_params=infer_params, data=data)
        
        # Get directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        direct_mean, direct_cov = normal_conditional_cumulants(mean, cov, data)
        
        assert jnp.allclose(pred_mean, direct_mean)
        assert jnp.allclose(pred_cov, direct_cov)


class TestLognormalSurrogate:
    """Tests for lognormal surrogate."""
    
    def test_unconditional_quantiles(self, simple_model):
        """Test unconditional quantiles with lognormal."""
        predict = Predict(simple_model, surrogate='lognormal', 
                            surrogate_kwargs={'translation': -0.5})
        infer_params = simple_model.get_infer_params_defaults()
        
        # Get quantiles from predictor
        pred_quantiles = predict.quantiles(infer_params=infer_params)
        
        # Get quantiles directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        params = extract_lognormal_params(mean, cov, translation=-0.5)
        direct_quantiles = lognormal_quantiles(
            [0.05, 0.25, 0.5, 0.75, 0.95],
            params['log_space_mean'],
            params['log_space_std'],
            translation=-0.5
        )
        
        assert jnp.allclose(pred_quantiles, direct_quantiles)
    
    def test_conditional_quantiles(self, simple_model):
        """Test conditional quantiles with lognormal."""
        predict = Predict(simple_model, surrogate='lognormal',
                            surrogate_kwargs={'translation': -0.5})
        infer_params = simple_model.get_infer_params_defaults()
        data = jnp.array([1.0])
        
        # Get conditional quantiles
        q_vals = [0.1, 0.9]
        pred_quantiles = predict.quantiles(q=q_vals, infer_params=infer_params, data=data)
        
        # Get directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        cond_mean, cond_cov = lognormal_conditional_cumulants(mean, cov, data, translation=-0.5)
        params = extract_lognormal_params(cond_mean, cond_cov, translation=-0.5)
        direct_quantiles = lognormal_quantiles(
            q_vals,
            params['log_space_mean'],
            params['log_space_std'],
            translation=-0.5
        )
        
        assert jnp.allclose(pred_quantiles, direct_quantiles)
    
    def test_conditional_cumulants(self, simple_model):
        """Test conditional_cumulants with lognormal."""
        predict = Predict(simple_model, surrogate='lognormal',
                            surrogate_kwargs={'translation': -0.5})
        infer_params = simple_model.get_infer_params_defaults()
        data = jnp.array([0.8])
        
        # Get from predictor
        pred_mean, pred_cov = predict.conditional_cumulants(infer_params=infer_params, data=data)
        
        # Get directly
        mean = simple_model.mean(infer_params)
        cov = simple_model.cov(infer_params)
        direct_mean, direct_cov = lognormal_conditional_cumulants(
            mean, cov, data, translation=-0.5
        )
        
        assert jnp.allclose(pred_mean, direct_mean)
        assert jnp.allclose(pred_cov, direct_cov)


class TestVmapCompatibility:
    """Tests for vmap over multiple infer_params."""
    
    def test_vmap_quantiles(self, simple_model):
        """Test vmap over multiple parameter sets."""
        predict = Predict(simple_model, surrogate='normal')
        
        # Create 3 different parameter sets
        params1 = {'log_beta': jnp.log(0.4)}
        params2 = {'log_beta': jnp.log(0.5)}
        params3 = {'log_beta': jnp.log(0.6)}
        
        # Stack into pytree for vmap
        stacked_params = jax.tree.map(
            lambda *args: jnp.stack(args),
            params1, params2, params3
        )
        
        # vmap over predictor.quantiles
        vmapped_quantiles = jax.vmap(
            lambda params: predict.quantiles(infer_params=params)
        )(stacked_params)
        
        # Should have shape (3, len(default_q), n_observables)
        # 3 parameter sets, 5 default quantiles, 2 observables
        assert vmapped_quantiles.shape == (3, 5, 2)
        
        # Verify results match individual calls
        q1 = predict.quantiles(infer_params=params1)
        assert jnp.allclose(vmapped_quantiles[0], q1)
    
    def test_vmap_conditional_quantiles(self, simple_model):
        """Test vmap with conditional quantiles."""
        predict = Predict(simple_model, surrogate='normal')
        data = jnp.array([1.2])
        
        # Create 2 parameter sets
        params1 = {'log_beta': jnp.log(0.45)}
        params2 = {'log_beta': jnp.log(0.55)}
        stacked_params = jax.tree.map(
            lambda *args: jnp.stack(args),
            params1, params2
        )
        
        # vmap with fixed data
        vmapped_quantiles = jax.vmap(
            lambda params: predict.quantiles(infer_params=params, data=data, q=[0.5])
        )(stacked_params)
        
        # Should have shape (2, 1, 1) - 2 params, 1 quantile, 1 unobserved
        assert vmapped_quantiles.shape == (2, 1, 1)


class TestErrorCases:
    """Test error handling."""
    
    def test_invalid_surrogate(self, simple_model):
        """Test error with invalid surrogate type."""
        with pytest.raises(ValueError, match="Unknown surrogate"):
            Predict(simple_model, surrogate='invalid')
    
    def test_data_too_long(self, simple_model):
        """Test error when data has too many observations."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        
        # Data longer than number of observables
        data = jnp.array([1.0, 2.0, 3.0])  # 3 values but only 2 observables
        
        with pytest.raises(ValueError, match="must be less than mean length"):
            predict.conditional_cumulants(infer_params=infer_params, data=data)


class TestEdgeCases:
    """Test edge cases."""
    
    def test_default_params(self, simple_model):
        """Test using default parameters (infer_params=None)."""
        predict = Predict(simple_model, surrogate='normal')
        
        # Should use model defaults
        quantiles = predict.quantiles()
        
        # Should match explicit defaults
        explicit_quantiles = predict.quantiles(
            infer_params=simple_model.get_infer_params_defaults()
        )
        
        assert jnp.allclose(quantiles, explicit_quantiles)
    
    def test_single_observation_conditional(self, simple_model):
        """Test conditional with single observation."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        data = jnp.array([1.5])  # Single observation
        
        # Should return quantiles for 1 unobserved variable
        quantiles = predict.quantiles(infer_params=infer_params, data=data)
        
        # Shape should be (len(default_q), 1)
        assert quantiles.shape == (5, 1)
    
    def test_custom_quantiles(self, simple_model):
        """Test with custom quantile values."""
        predict = Predict(simple_model, surrogate='normal')
        infer_params = simple_model.get_infer_params_defaults()
        
        # Custom q values
        q_vals = [0.1, 0.9]
        quantiles = predict.quantiles(q=q_vals, infer_params=infer_params)
        
        # Should have shape (2, 2) - 2 quantiles, 2 observables
        assert quantiles.shape == (2, 2)
