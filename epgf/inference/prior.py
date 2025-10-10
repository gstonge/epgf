"""
The module is optimized with JAX for efficient automatic differentiation and JIT compilation.

Classes:
    LogGamma_prior: Class to define a log-gamma prior
    Laplace_prior: Class to define a Laplace log prior
    Normal_prior: Class to define a normal log prior
    Exponential_prior: Class to define an exponential log prior

Functions in each Class:
    logprior: Log-probability density function of the Gaussian prior
    grad_logprior: Analytical gradient of the log-prior for efficient optimization
"""


import jax
import jax.numpy as jnp

class LogGammaPrior:
    """
    Simple log-gamma prior for a single scalar parameter

    This represents a prior distribution for a log-transformed positive parameter.
    If X ~ Gamma(shape, scale), then Y = log(X) follows this distribution.
    
    Attributes:
        key:        Name of the parameter for which we want to define the prior inside the infer_params dict 
        shape:      Shape parameter (alpha > 0)
        scale:      Scale parameter (theta > 0)
    """

    def __init__(self, key, shape, scale):
        # shape and scale are hyperparameters for the gamma prior
        # key is the name of the parameter for which we want to define the prior inside the infer_params dict
        self.logprior = jax.jit(lambda infer_params: (-jax.scipy.special.gammaln(shape) - shape * jnp.log(scale) + 
                shape * infer_params[key] - jnp.exp(infer_params[key])/scale))
        self.grad_logprior = jax.grad(self.logprior)



class LaplacePrior:
    """
    Simple Laplace log prior for a single scalar parameter

    
    Attributes:
        key:        Name of the parameter for which we want to define the prior inside the infer_params dict 
        loc:        Location parameter (center)
        scale:      Scale parameter (spread)
    """

    def __init__(self, key, loc, scale):
        self.logprior = jax.jit(lambda infer_params: -jnp.log(2 * scale) - jnp.abs(infer_params[key] - loc) / scale)
        self.grad_logprior = jax.grad(self.logprior)

class NormalPrior:
    """
    Simple Normal log prior for a single scalar parameter

    Attributes:
        key:        Name of the parameter for which we want to define the prior inside the infer_params dict 
        mean:       Mean parameter 
        std:        Standard deviation parameter 
    """

    def __init__(self, key, mean, std):
        self.logprior = jax.jit(lambda infer_params: -0.5 * jnp.log(2 * jnp.pi) - jnp.log(std) - 0.5 * ((infer_params[key] - mean ) / std)**2)
        self.grad_logprior = jax.grad(self.logprior)


