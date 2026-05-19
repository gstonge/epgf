"""
This module provides point estimate methods for parameter estimation. It implements
a Maximum A Posteriori (MAP) estimation using gradient-based optimization.

The methods are designed to work with log-posterior functions from the posterior
module and use optax for optimization.

Functions:
    map_estimate: Maximum A Posteriori estimation using Adam optimizer
"""

from functools import partial

import jax
import optax
import jax.numpy as jnp


def map_estimate(posterior_fn, x0, lr=0.1, rtol=1e-8, max_iter=1000, runtime_params=None):
    """Maximum A Posteriori estimation using gradient-based optimization.

    Finds the mode of the posterior distribution using the Adam optimizer.
    Minimizes the negative log-posterior.

    Args:
        posterior_fn (callable): posterior/log-posterior function to maximize. Should take
            a parameter vector and return a scalar log-probability.
        x0 (dict): Initial parameter values for optimization.
        lr (float, optional): Learning rate for Adam optimizer. Defaults to 0.01.
        rtol (float, optional): Relative tolerance for convergence criterion.
            Optimization stops when relative change in loss is below this threshold.
            Defaults to 1e-8.
        max_iter (int, optional): Maximum number of optimization iterations.
            Defaults to 1000.
        runtime_params (dict, optional): Runtime parameter overrides bound to
            ``posterior_fn`` for the duration of optimization. If None, the
            posterior's own runtime defaults are used.

    Returns:
        jnp.ndarray: Optimized parameter values at the MAP estimate.
    """
    if runtime_params is not None:
        posterior_fn = partial(posterior_fn, runtime_params=runtime_params)

    # Minimize negative of objective
    loss_fn = lambda p: -posterior_fn(p)

    # Setup optimizer
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(x0)
    x = x0

    prev_loss = float('inf')

    # Optimization loop
    converged = False
    for i in range(max_iter):
        loss, grads = jax.value_and_grad(loss_fn)(x)
        updates, opt_state = optimizer.update(grads, opt_state)
        x = optax.apply_updates(x, updates)

        # Check relative convergence
        if jnp.abs((prev_loss - loss) / prev_loss) < rtol:
            print(f"Converged at iteration {i}")
            converged = True
            break

        prev_loss = loss
    if not converged:
        print("Did not converge")

    return x

