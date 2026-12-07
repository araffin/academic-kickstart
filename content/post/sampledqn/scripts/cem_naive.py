"""Naive Cross-Entropy Method (CEM) benchmark.

Maximizes a smooth test function with a known global maximum using the
*naive* CEM implementation: a Python ``for``-loop that samples and
evaluates the objective one candidate at a time (NumPy, no vectorization).

The test problem is an anisotropic quadratic bowl:

    f(x) = -sum_i (w_i * (x_i - c_i)) ** 2,   x in [-5, 5] ** dim

with a global maximum of 0.0 at x = c. The companion script
``cem_jax.py`` solves the *same* problem with the *same* CEM
hyperparameters, but evaluates all candidates in one jit-compiled,
vectorized call, so both scripts can be compared fairly.

How to run (from the ``jax`` conda env)::

    python cem_naive.py

More rigorous timing statistics with hyperfine (no JIT to worry about
here, the whole process is the benchmark)::

    hyperfine --min-runs 5 'python cem_naive.py'
"""

import time

import numpy as np

# Problem definition (keep in sync with cem_jax.py)
DIM = 16
ACTION_LOW = -5.0
ACTION_HIGH = 5.0
CENTER = np.linspace(0.5, -0.5, DIM)
WEIGHTS = np.linspace(1.0, 4.0, DIM)

# CEM hyperparameters (keep in sync with cem_jax.py)
N_CANDIDATES = 10_000
N_ITERATIONS = 30
ELITE_RATIO = 0.1
INITIAL_STD = 5.0
MIN_STD = 1e-3
SEED = 0
N_BENCH_RUNS = 5


def objective(x: np.ndarray) -> float:
    """Anisotropic quadratic bowl to maximize (max 0.0 at x=CENTER).

    :param x: candidate point, shape (DIM,)
    :return: objective value (negative squared weighted distance)
    """
    return -float(np.sum((WEIGHTS * (x - CENTER)) ** 2))


def run_cem_once(rng: np.random.Generator) -> tuple[float, float]:
    """Run one CEM optimization from the initial distribution.

    :param rng: NumPy random generator (seeded for reproducibility)
    :return: (best value found, max |mu - c| of the final CEM mean)
    """
    n_elites = max(1, int(N_CANDIDATES * ELITE_RATIO))
    mu = np.zeros(DIM)
    sigma = np.full(DIM, INITIAL_STD)
    best_value = -np.inf

    for _ in range(N_ITERATIONS):
        # Naive part: sample and evaluate one candidate at a time
        values = np.empty(N_CANDIDATES)
        candidates = np.empty((N_CANDIDATES, DIM))
        for i in range(N_CANDIDATES):
            candidate = rng.normal(mu, sigma)
            candidate = np.clip(candidate, ACTION_LOW, ACTION_HIGH)
            candidates[i] = candidate
            values[i] = objective(candidate)

        # Keep the elite candidates and refit the sampling distribution
        elite_indices = np.argpartition(values, -n_elites)[-n_elites:]
        elites = candidates[elite_indices]
        best_value = max(best_value, float(values[elite_indices].max()))
        mu = elites.mean(axis=0)
        sigma = np.maximum(elites.std(axis=0), MIN_STD)

    return best_value, float(np.abs(mu - CENTER).max())


def main() -> None:
    """Benchmark the naive CEM implementation and print the results."""
    run_times = []
    best_value = 0.0
    mean_error = 0.0
    for _ in range(N_BENCH_RUNS):
        rng = np.random.default_rng(SEED)
        start = time.perf_counter()
        best_value, mean_error = run_cem_once(rng)
        run_times.append(time.perf_counter() - start)

    total_evals = N_CANDIDATES * N_ITERATIONS
    print("Naive CEM benchmark (Python loop, one candidate at a time)")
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
        f"loop time     : {np.mean(run_times):.3f} s "
        f"(+/- {np.std(run_times):.3f} s, {N_BENCH_RUNS} runs)"
    )


if __name__ == "__main__":
    main()
