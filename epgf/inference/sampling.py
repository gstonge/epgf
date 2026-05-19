"""
This module provides sampling algorithms for posterior inference of epidemiological
model parameters. It implements Hamiltonian Monte Carlo (HMC) sampling using JAX 
automatic differentiation.

The methods are designed to work with log-posterior functions from the posterior
module and uses the BlackJAX library.

Functions:
    hmc_sampling: Hamiltonian Monte Carlo sampling using NUTS algorithm
"""

from functools import partial

import jax
import jax.numpy as jnp
import blackjax
from fastprogress.fastprogress import progress_bar

def hmc_sampling(logposterior, infer_params_init, warmup_steps=100, num_samples=100,
                 seed=0, verbose=True, runtime_params=None):
    """Hamiltonian Monte Carlo sampling from the posterior distribution.

    Performs Bayesian inference using the No-U-Turn Sampler (NUTS) variant of
    Hamiltonian Monte Carlo. Includes a warmup phase followed by sampling
    from the posterior.

    Args:
        logposterior (callable): Log-posterior density function to sample from.
            Should take a parameter vector and return a scalar log-probability.
        infer_params_init (dict): Initial inferable parameter values for the sampler.
        warmup_steps (int): Number of warmup iterations
        num_samples (int): Number of posterior samples to collect
        seed (int): Seed for the RNG.
        verbose (bool, optional): Whether to display progress bars during sampling.
            Defaults to True.
        runtime_params (dict, optional): Runtime parameter overrides bound to
            ``logposterior`` for the duration of sampling. If None, the
            logposterior's own runtime defaults are used.

    Returns:
        tuple: A tuple containing:
            - samples (pytree): Posterior samples in stacked format
            - infos (pytree): Diagnostic information from each sampling step in stacked format
    """
    if runtime_params is not None:
        logposterior = partial(logposterior, runtime_params=runtime_params)

    rng_key = jax.random.key(seed)
    warmup_key, rng_key = jax.random.split(rng_key, 2)
    sample_keys = jax.random.split(rng_key, num_samples)

    #warmup and identify good hmc parametrization
    warmup = blackjax.window_adaptation(blackjax.nuts, logposterior, progress_bar=verbose)
    (state, hmc_parameters), _ = warmup.run(warmup_key, infer_params_init, num_steps=warmup_steps)

    # Build HMC kernel
    hmc = blackjax.nuts(logdensity_fn=logposterior,**hmc_parameters)
    hmc_kernel = jax.jit(hmc.step)

    #sample
    samples = []
    infos = []
    iterator = range(num_samples)
    if verbose:
        print('Starting HMC sampling')
        iterator = progress_bar(iterator)
    for i in iterator:
        state, info = hmc_kernel(sample_keys[i], state)
        samples.append(state.position)
        infos.append(info)

    return jax.tree.map(lambda *xs: jnp.stack(xs), *samples),\
           jax.tree.map(lambda *xs: jnp.stack(xs), *infos)
