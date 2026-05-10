# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workflow

**Always ask before editing files.** Present your proposed approach and wait for explicit approval before making any code changes. This applies to all file modifications — implementation, tests, docstrings, config, etc.

## Project Overview

**ePGF** is a Python framework for epidemic modeling and Bayesian inference using probability generating functions (PGF). It enables building probabilistic compartmental epidemic models and inferring parameters from epidemiological data via MCMC or MAP estimation.

## Commands

```bash
# Install package in editable mode with dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest tests/

# Run a single test file
pytest tests/test_surrogate_likelihood.py

# Run a single test
pytest tests/test_density.py::test_normal_log_density
```

## Architecture

The package has three main submodules:

### `epgf.model`
- **`base.py` → `Model`**: Base class managing fixed, inferable, and virtual parameters. Supports parameter transforms (`log`, `logit`) and time-varying parameters.
- **`epi_model.py` → `EpiModel`**: Main user-facing class. Extends `Model` with compartmental epidemic state management. Users define model processes via decorators (`@transition()`, `@contagion()`, `@mobility()`, `@initial_condition()`). The class computes PGF/CGF and their derivatives (`mean()`, `cov()`, `dmean()`, `dcov()`).
- **`likelihood.py` → `LogLikelihood()`**: Factory that returns a JIT-compiled log-likelihood function using surrogate normal/lognormal distributions over cumulants. Uses custom VJP to avoid materializing full Jacobians.
- **`predict.py` → `Predict`**: Computes quantiles, conditional cumulants, and samples from fitted models.
- **`surrogate.py`**: Normal and lognormal surrogate likelihood implementations.

### `epgf.inference`
- **`posterior.py` → `LogPosterior()`**: Factory combining likelihood + priors/hyperpriors into a single JIT-compiled unnormalized log-posterior.
- **`density.py`**: Log-density factories: `NormalLogDensity`, `LaplaceLogDensity`, `LogGammaLogDensity`, `Matern3halfLogDensity` (GP prior). These replace the deprecated `*LogPrior` classes.
- **`sampling.py` → `hmc_sampling()`**: NUTS sampler via BlackJAX with warmup phase.
- **`point_estimate.py` → `map_estimate()`**: Adam-based MAP estimation via optax.

### `epgf.utils`
- **`sparse.py`**: `stack_bcoo()` for sparse JAX array operations.
- **`mixture.py`**: `mixture_cumulants()` for mixture distribution moments.

## Key Design Patterns

**Factory pattern for compiled functions**: `LogLikelihood()`, `LogPosterior()`, and density factories all return closures that capture model state and are JIT-compiled by JAX. Parameters are passed as dicts with string keys.

**Decorator-based model definition**: Model processes are registered via decorators on Python functions inside a model context, making model specification declarative.

**JAX-native**: All numerical operations use JAX arrays. Gradients flow through the PGF machinery. Custom VJP rules are used in `likelihood.py` for performance.

**Parameter categories**: Parameters fall into `fixed` (constants), `inferable` (sampled/optimized), or `virtual` (derived from others via transforms). Time-varying parameters are stored separately and resolved at runtime.

## Active Design Work

`FLEXIBLE_OBSERVABLES_DESIGN.md` describes a planned API change to support observables from multiple states (e.g., wastewater surveillance). The proposed API uses `define_observable()`, `add_contribution()`, and `@contribution()` decorators — not yet implemented.
