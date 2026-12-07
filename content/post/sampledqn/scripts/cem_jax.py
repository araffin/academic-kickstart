"""Optimized Cross-Entropy Method (CEM) benchmark with JAX.

Solves the *same* problem as ``cem_naive.py`` (anisotropic quadratic
bowl with a known global maximum) with the optimized CEM
implementation: a single ``jax.jit``-compiled step per iteration that
samples all candidates in one batch, evaluates the objective with
``jax.vmap``, selects the elites with ``jax.lax.top_k`` and refits the
sampling distribution.

JIT compilation is a one-off cost paid on the *first* call to the
compiled step. It is measured and reported separately, never mixed
into the steady-state timing below. To keep JIT out of repeated runs
(e.g. under ``hyperfine``), this script enables JAX's persistent
compilation cache next to the script: the first run fills the cache
(and reports the true compilation time), later runs only load the
cached binaries.

How to run (from the ``jax`` conda env)::

    python cem_jax.py                       # 1st run: fills the compile cache
    python cem_jax.py                       # later runs: steady state
    hyperfine --min-runs 10 'python cem_jax.py'
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.compilation_cache import compilation_cache

# Persistent compilation cache: one-off JIT cost instead of per-run.
# The min-compile-time gate defaults to 1.0 s, which would skip caching
# our (much faster) compilations, so lower it to 0.
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
compilation_cache.set_cache_dir(str(Path(__file__).parent / "jax_compile_cache"))

# Problem definition (keep in sync with cem_naive.py)
DIM = 16
ACTION_LOW = -5.0
ACTION_HIGH = 5.0
CENTER = jnp.linspace(0.5, -0.5, DIM)
WEIGHTS = jnp.linspace(1.0, 4.0, DIM)

# CEM hyperparameters (keep in sync with cem_naive.py)
N_CANDIDATES = 10_000
N_ITERATIONS = 30
ELITE_RATIO = 0.1
INITIAL_STD = 5.0
MIN_STD = 1e-3
SEED = 0
N_BENCH_RUNS = 5
N_ELITES = max(1, int(N_CANDIDATES * ELITE_RATIO))

# (new mu, new sigma, best value of the iteration, best action of the iteration)
CemStepResult = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def objective(x: jax.Array) -> jax.Array:
    """Anisotropic quadratic bowl to maximize (max 0.0 at x=CENTER).

    :param x: candidate point, shape (DIM,)
    :return: objective value (negative squared weighted distance)
    """
    return -jnp.sum((WEIGHTS * (x - CENTER)) ** 2)


@jax.jit
def cem_step(mu: jax.Array, sigma: jax.Array, key: jax.Array) -> CemStepResult:
    """One CEM iteration: sample, evaluate, select elites, refit.

    :param mu: current sampling distribution mean
    :param sigma: current sampling distribution standard deviation
    :param key: JAX PRNG key
    :return: new distribution parameters and the best candidate found
    """
    _, sample_key = jax.random.split(key)
    candidates = mu + sigma * jax.random.normal(sample_key, (N_CANDIDATES, DIM))
    candidates = jnp.clip(candidates, ACTION_LOW, ACTION_HIGH)
    values = jax.vmap(objective)(candidates)
    top_values, top_indices = jax.lax.top_k(values, N_ELITES)
    elites = candidates[top_indices]
    new_mu = elites.mean(axis=0)
    new_sigma = jnp.maximum(elites.std(axis=0), MIN_STD)
    # top_k returns values in descending order, so slot 0 is the best candidate
    return new_mu, new_sigma, top_values[0], candidates[top_indices[0]]


def main() -> None:
    """Benchmark the JAX CEM implementation and print the results."""
    base_key = jax.random.PRNGKey(SEED)
    initial_mu = jnp.zeros(DIM)
    initial_sigma = jnp.full(DIM, INITIAL_STD)

    # One-off first-call cost: true JIT compilation on a cold cache,
    # cached-binary loading on a warm cache. Reported, never timed below.
    first_call_start = time.perf_counter()
    cem_step(initial_mu, initial_sigma, jax.random.fold_in(base_key, 2**31))
    first_call_time = time.perf_counter() - first_call_start

    run_times = []
    best_value = float("-inf")
    mean_error = 0.0
    for run in range(N_BENCH_RUNS):
        key = jax.random.fold_in(base_key, run)
        mu, sigma = initial_mu, initial_sigma
        start = time.perf_counter()
        for _ in range(N_ITERATIONS):
            key, step_key = jax.random.split(key)
            mu, sigma, iteration_best, _ = cem_step(mu, sigma, step_key)
            best_value = max(best_value, float(iteration_best))
        run_times.append(time.perf_counter() - start)
        mean_error = float(jnp.abs(mu - CENTER).max())

    total_evals = N_CANDIDATES * N_ITERATIONS
    print("JAX CEM benchmark (jit + vmap, batched over candidates)")
    print(
        f"problem       : anisotropic quadratic bowl, dim={DIM}, "
        f"box [{ACTION_LOW}, {ACTION_HIGH}], max 0.0 at c"
    )
    print(
        f"cem settings  : {N_CANDIDATES} candidates/iter, {N_ITERATIONS} iters, "
        f"{ELITE_RATIO:.0%} elite, seed={SEED}"
    )
    print(f"best value    : {best_value:.6f}")
    print(f"max |mu - c|  : {mean_error:.6f}")
    print(f"evaluations   : {total_evals} per run")
    print(
        f"first call    : {first_call_time:.3f} s "
        f"(one-off JIT compilation / cache load, excluded below)"
    )
    print(
        f"loop time     : {np.mean(run_times):.3f} s "
        f"(+/- {np.std(run_times):.3f} s, {N_BENCH_RUNS} steady-state runs)"
    )


if __name__ == "__main__":
    main()
