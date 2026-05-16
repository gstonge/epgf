"""Benchmark harness for LogLikelihood / LogPosterior API variants.

Two model fixtures (small and medium) exercise the forward, backward, cold-
compile, and jaxpr-size dimensions. HMC end-to-end is included for the small
model only — its run dominates total benchmark time.

Run once per branch and append to the same CSV for cross-branch comparison:

    python benchmarks/bench_likelihood_api.py --label baseline
    # ... checkout the other branch ...
    python benchmarks/bench_likelihood_api.py --label variant-b

The two builders below assume the dev API (LogPosterior(model, data, loglik,
*densities), LogLikelihood(model, surrogate=...)). When the refactor lands,
swap the calls inside small_model and medium_model.
"""

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

import epgf


def _block(result):
    """Force JAX evaluation, return unchanged."""
    return jax.tree.map(
        lambda x: x.block_until_ready() if hasattr(x, 'block_until_ready') else x,
        result,
    )


# --- Model fixtures --------------------------------------------------------

def small_model():
    """SIR with log-transformed rates and two observables (no extra densities)."""
    model = epgf.EpiModel(states=['infectious', 'recovered'], num_categories=1)
    model.add_param('beta', 0.2, param_type='infer', transform='log')
    model.add_param('mu', 0.1, param_type='infer', transform='log')
    model.add_param('contact_matrix', jnp.array([[0.1]]), param_type='fixed')
    model.add_transition('infectious', 'recovered', 'mu')
    model.add_contagion('infectious', 'infectious', 'beta', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.mean(x['infectious']) ** 2

    model.add_observable('new_infectious', jnp.array([1]))
    model.add_observable('new_infectious', jnp.array([2]))

    data = jnp.array([1.5, 2.5])
    loglik = epgf.LogLikelihood(model, variate=data, surrogate='normal')
    logpost = epgf.LogPosterior(model, loglik)
    return model, logpost, data


def medium_model():
    """SLIR, 8 weekly observables, lognormal surrogate, two priors.

    The logit + log transforms each induce one virtual parameter (the inverse
    transform back to original space), so this also exercises the virtual
    resolver.
    """
    model = epgf.EpiModel(states=['latent', 'infectious', 'recovered'], num_categories=1)
    model.add_param('progress_prob', 0.2, param_type='fixed')
    model.add_param('recovery_prob', 0.3, param_type='fixed')
    model.add_param('contact_matrix', jnp.array([[15.]]), param_type='fixed')
    model.add_param('transmission_prob', 0.025, param_type='infer', transform='logit')
    model.add_param('initial_cluster_size', 10., param_type='infer', transform='log')
    model.add_transition('latent', 'infectious', 'progress_prob')
    model.add_transition('infectious', 'recovered', 'recovery_prob')
    model.add_contagion('infectious', 'latent', 'transmission_prob', 'contact_matrix')
    model.set_initial_condition('initial_cluster_size', ['latent', 'infectious'], dist='poisson')

    num_weeks = 8
    for w in range(num_weeks):
        model.add_observable('new_infectious', list(range(7 * w + 1, 7 * (w + 1) + 1)))

    predict = epgf.Predict(model, surrogate='lognormal',
                           surrogate_kwargs={'translation': -0.5})
    data = jnp.round(predict.sample(seed=53, num_samples=1)[0])

    loglik = epgf.LogLikelihood(model, variate=data, surrogate='lognormal',
                                surrogate_kwargs={'translation': -0.5})
    d1 = epgf.NormalLogDensity('logit_transmission_prob',
                               mean=jnp.log(0.025 / 0.975), std=1.0)
    d2 = epgf.LogGammaLogDensity('log_initial_cluster_size',
                                 shape=2.0, scale=5.0)
    logpost = epgf.LogPosterior(model, loglik, d1, d2)
    return model, logpost, data


def large_model():
    """SLIR with daily-resolution time-varying transmission and Matern GP prior.

    70 inferable parameters (one per day after the log transform) feed a
    time-varying transmission rate. The likelihood aggregates daily incidence
    into 10 weekly observables. A Matern 3/2 GP density over the full
    log-transmission series exercises a 70x70 Cholesky-solve per call. This
    stress-tests the virtual resolver (auto-virtual from the log transform),
    the time-slicer, and a non-trivial density.
    """
    num_days = 70
    num_weeks = num_days // 7

    model = epgf.EpiModel(states=['latent', 'infectious', 'recovered'], num_categories=1)
    model.add_param('progress_prob', 0.2, param_type='fixed')
    model.add_param('recovery_prob', 0.3, param_type='fixed')
    model.add_param('transmission_scale', jnp.array([0.5] * 35 + [0.3] * 35),
                    param_type='infer', time_varying=True, transform='log')
    model.add_param('contact_matrix', jnp.array([[1.]]), param_type='fixed')
    model.add_param('n', 1000., param_type='fixed')

    model.add_transition('latent', 'infectious', 'progress_prob')
    model.add_transition('infectious', 'recovered', 'recovery_prob')
    model.add_contagion('infectious', 'latent', 'transmission_scale', 'contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.exp(params['n'] * (
            0.5 * jnp.mean(x['infectious']) + 0.5 * jnp.mean(x['latent']) - 1
        ))

    for w in range(num_weeks):
        model.add_observable('new_latent', jnp.arange(7 * w, 7 * (w + 1)),
                             func=lambda y, params: 0.5 * y + 0.5)

    predict = epgf.Predict(model, surrogate='lognormal',
                           surrogate_kwargs={'translation': -0.5})
    data = jnp.round(predict.sample(seed=15, num_samples=1)[0])

    loglik = epgf.LogLikelihood(model, variate=data, surrogate='lognormal',
                                surrogate_kwargs={'translation': -0.5})
    gp = epgf.Matern3halfLogDensity('log_transmission_scale',
                                    mean=-0.2, length_scale=7.0,
                                    magnitude=0.2, size=num_days)
    logpost = epgf.LogPosterior(model, loglik, gp)
    return model, logpost, data


BUILDERS = {'small': small_model, 'medium': medium_model, 'large': large_model}


# HMC params: scale down for the large model to keep total bench runtime bounded.
HMC_CONFIG = {
    'small': (200, 500),
    'medium': (200, 500),
    'large': (100, 200),
}


# --- Metric helpers --------------------------------------------------------

def time_call(fn, args, n_warmup=5, n_iter=30):
    """Time fn(*args) post-JIT warmup. Returns list of seconds."""
    for _ in range(n_warmup):
        _block(fn(*args))
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _block(fn(*args))
        times.append(time.perf_counter() - t0)
    return times


def time_compile(builder, n_iter=3):
    """Time from cold cache to first-eval-blocked. Captures trace + XLA compile."""
    times = []
    for _ in range(n_iter):
        jax.clear_caches()
        gc.collect()
        t0 = time.perf_counter()
        model, logpost, _ = builder()
        infer = model.get_infer_params_defaults()
        _block(logpost(infer))
        times.append(time.perf_counter() - t0)
    return times


def jaxpr_size(fn, args):
    """Length of the str-form jaxpr — a rough graph-complexity proxy."""
    return len(str(jax.make_jaxpr(fn)(*args)))


def time_hmc(logpost, infer_init, n_warmup=200, n_samples=500, n_runs=10):
    """End-to-end HMC wall time including warmup."""
    times = []
    for run_idx in range(n_runs):
        t0 = time.perf_counter()
        samples, _ = epgf.hmc_sampling(
            logpost, infer_init,
            warmup_steps=n_warmup, num_samples=n_samples,
            seed=run_idx, verbose=False,
        )
        _block(samples)
        times.append(time.perf_counter() - t0)
    return times


# --- Driver ----------------------------------------------------------------

def run_model(label, name, builder, rows, with_hmc):
    print(f'[{name}] building...')
    model, logpost, _ = builder()
    infer = model.get_infer_params_defaults()
    grad_fn = jax.jit(jax.grad(logpost))

    print(f'[{name}] forward...')
    fwd = time_call(logpost, (infer,))
    print(f'[{name}] backward...')
    bwd = time_call(grad_fn, (infer,))
    print(f'[{name}] compile...')
    comp = time_compile(builder)
    print(f'[{name}] jaxpr...')
    jx_fwd = jaxpr_size(logpost, (infer,))
    jx_bwd = jaxpr_size(grad_fn, (infer,))

    rows.append((label, name, 'forward_us_median', 1e6 * statistics.median(fwd)))
    rows.append((label, name, 'forward_us_stdev', 1e6 * statistics.stdev(fwd)))
    rows.append((label, name, 'backward_us_median', 1e6 * statistics.median(bwd)))
    rows.append((label, name, 'backward_us_stdev', 1e6 * statistics.stdev(bwd)))
    rows.append((label, name, 'compile_s_median', statistics.median(comp)))
    rows.append((label, name, 'jaxpr_chars_fwd', jx_fwd))
    rows.append((label, name, 'jaxpr_chars_bwd', jx_bwd))

    if with_hmc:
        n_warmup, n_samples = HMC_CONFIG.get(name, (200, 500))
        print(f'[{name}] hmc (warmup={n_warmup}, samples={n_samples})...')
        hmc = time_hmc(logpost, infer, n_warmup=n_warmup, n_samples=n_samples)
        rows.append((label, name, 'hmc_s_median', statistics.median(hmc)))
        rows.append((label, name, 'hmc_s_stdev', statistics.stdev(hmc) if len(hmc) > 1 else 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True,
                    help='Branch label, e.g. "baseline" or "variant-b".')
    ap.add_argument('--output', default='benchmarks/results.csv')
    ap.add_argument('--models', default='small,medium,large',
                    help='Comma-separated list of model fixtures to run.')
    ap.add_argument('--skip-hmc', action='store_true',
                    help='Skip the end-to-end HMC timing (faster runs).')
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.models.split(','):
        name = name.strip()
        if name not in BUILDERS:
            raise SystemExit(f'unknown model {name!r}; choose from {sorted(BUILDERS)}')
        run_model(args.label, name, BUILDERS[name], rows, with_hmc=not args.skip_hmc)

    write_header = not out_path.exists()
    with out_path.open('a', newline='') as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(['label', 'model', 'metric', 'value'])
        for row in rows:
            w.writerow(row)

    print()
    print(f'wrote {len(rows)} rows to {out_path}')
    print()
    print(f'{"model":8s} {"metric":24s} {"value":>14s}')
    for _, model, metric, value in rows:
        fmt = '.3f' if 'us' in metric or '_s_' in metric else '.0f'
        print(f'{model:8s} {metric:24s} {value:>14{fmt}}')


if __name__ == '__main__':
    main()
