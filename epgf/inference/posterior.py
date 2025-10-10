"""
Posterior distribution factory for epidemic inference.

This module provides a factory to create log-posterior functions by combining
cumulative generating functions (CGF) with priors. The resulting
function uses custom VJP (Vector-Jacobian product) definition for efficient
gradient computation in optimization and sampling algorithms.

Functions:
    Logposterior: Factory function to create log-posterior with custom gradients
"""

import jax
import jax.numpy as jnp
import scipy
import numpy as np
from functools import reduce


def Logposterior(data, model, *priors):
    """Create a log-posterior function.

    Factory function that combines a cumulative generating function (likelihood model)
    with prior objects to create a log-posterior (unnormalized) function. The resulting
    function uses custom VJP definition with analytical gradients for efficient
    automatic differentiation.

    Args:
        model: EpiModel object with loglikelihood and grad_loglikelihood methods
        data: Data to be passed to the likelihood function
        priors: Prior objects with logprior and grad_logprior methods

    Returns:
        callable: Unnormalized log-posterior function with signature logposterior(infer_params)
                  that computes log(likelihood) + log(prior) with custom analytical gradients

                  The logposterior function takes infer_params, a dictionary of parameters as arguments.
    """

    @jax.custom_vjp
    def logposterior(infer_params):
        """Log posterior = log likelihood + log prior"""
        ll = model.loglikelihood(infer_params, data)
        lp = sum([prior.logprior(infer_params) for prior in priors])
        return ll + lp

    def logposterior_fwd(infer_params):
        """Forward pass: compute primal output and save residuals for backward pass"""
        primal_out = logposterior(infer_params)
        return primal_out, infer_params

    def logposterior_bwd(infer_params, g):
        """Backward pass: compute gradient using analytical derivatives"""
        # Compute analytical gradients for loglikelihood and logprior
        grad_ll = model.grad_loglikelihood(infer_params, data)
        grad_lps = [prior.grad_logprior(infer_params) for prior in priors]

        # Combine gradients element-wise using functools.reduce
        gradient = reduce(
            lambda acc, grad: jax.tree.map(lambda x, y: x + y, acc, grad),
            grad_lps + [grad_ll]
        )

        # Scale by cotangent g (scalar from upstream)
        gradient_scaled = jax.tree.map(lambda grad_val: grad_val * g, gradient)

        return (gradient_scaled,)

    logposterior.defvjp(logposterior_fwd, logposterior_bwd)

    return logposterior
