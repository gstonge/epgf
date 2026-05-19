"""Profile the forward call on the large model to locate per-call overhead.

Breaks down:
- Total wall time of logposterior(infer).
- Time of the lowered+compiled XLA module called directly (no pytree dispatch).
- Time of just constructing the merged params dict (the LP body up to the first
  density call).
- cProfile of the top Python frames.

Usage:
    python benchmarks/profile_forward.py
"""

import cProfile
import io
import pstats
import statistics
import time

import jax
import jax.numpy as jnp

import epgf
from epgf.model.base import MergedParams


def large_model():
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


def _block(x):
    return x.block_until_ready() if hasattr(x, 'block_until_ready') else x


def time_loop(fn, args, n_iter):
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _block(fn(*args))
        times.append(time.perf_counter() - t0)
    return times


def fmt_us(seconds):
    return f'{seconds * 1e6:7.1f} us'


def main():
    print('building large_model...')
    model, logpost, _ = large_model()
    infer = model.get_infer_params_defaults()

    # Warm JIT
    for _ in range(10):
        _block(logpost(infer))

    N = 500

    # 1) Normal call: full dispatch through jax.jit
    times = time_loop(logpost, (infer,), N)
    print(f'\n[A] logpost(infer) total          median={fmt_us(statistics.median(times))} stdev={fmt_us(statistics.stdev(times))}')

    # 2) Lowered+compiled XLA, called directly. JAX's Compiled.__call__ still
    # does pytree-validation, but skips trace-cache lookup and Python wrapping
    # over the regular jit dispatch.
    compiled = logpost.lower(infer).compile()
    times = time_loop(compiled, (infer,), N)
    print(f'[B] compiled(infer)               median={fmt_us(statistics.median(times))} stdev={fmt_us(statistics.stdev(times))}')

    # 3) Merge alone: time the params construction (LP body before density calls)
    fixed = model.get_fixed_params()
    resolver = model.virtual_params_resolver
    def merge_only(infer_in):
        return MergedParams(fixed | infer_in | resolver(infer_in))
    merge_jit = jax.jit(merge_only)
    for _ in range(10):
        _block(merge_jit(infer))
    times = time_loop(merge_jit, (infer,), N)
    print(f'[C] merge_jit(infer) merge only   median={fmt_us(statistics.median(times))} stdev={fmt_us(statistics.stdev(times))}')

    # 4) cProfile the normal call
    print('\n[D] cProfile of 500 logpost(infer) calls (top 20 cumulative)\n')
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(500):
        _block(logpost(infer))
    pr.disable()
    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats('cumulative')
    ps.print_stats(20)
    print(buf.getvalue())


if __name__ == '__main__':
    main()
