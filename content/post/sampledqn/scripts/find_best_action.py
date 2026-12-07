"""Naive vs vectorized find_best_action benchmark (uniform sampling).

Benchmarks the two ways to implement the SampleDQN "find the best
action by sampling" step, in two experiments:

1. Math: the Q value stand-in is the anisotropic quadratic bowl (the
   same problem as the CEM scripts), pure NumPy.
2. NN: the Q value stand-in is a small randomly initialized PyTorch
   network taking (observation, action) as input.

Each experiment compares:
- naive: the blog's original loop - sample one uniform candidate at a
  time, evaluate the Q value one at a time, keep the best so far.
- vectorized: sample all candidates at once, evaluate the Q values in
  one batched call.

Both arms of each experiment draw their candidates from the same
seeded NumPy generator and use the same Q value function, so they
search the exact same problem.

How to run (from the ``jax`` conda env)::

    python find_best_action.py
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

# Problem definition (keep in sync with the CEM scripts)
DIM = 16
CENTER = np.linspace(0.5, -0.5, DIM)
WEIGHTS = np.linspace(1.0, 4.0, DIM)

# Uniform sampling range (uniform sampling needs bounds, unlike CEM
# on the unbounded bowl)
ACTION_LOW = -5.0
ACTION_HIGH = 5.0

# Benchmark settings
N_CANDIDATES = 10_000
N_BENCH_RUNS = 10
SEED = 0

# Small Q network settings
HIDDEN_UNITS = 64
INPUT_DIM = 2 * DIM  # concat(observation, action)


def run_both_arms(
    naive_search: Callable[[], Any],
    vectorized_search: Callable[[], Any],
) -> tuple[Any, Any, list[float], list[float]]:
    """Time both search arms over N_BENCH_RUNS identical runs.

    :param naive_search: callable performing one naive search
    :param vectorized_search: callable performing one vectorized search
    :return: (naive result, vectorized result, naive times, vectorized times)
    """
    naive_times = []
    vectorized_times = []
    best_result = None
    vectorized_result = None
    for _ in range(N_BENCH_RUNS):
        start = time.perf_counter()
        best_result = naive_search()
        naive_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        vectorized_result = vectorized_search()
        vectorized_times.append(time.perf_counter() - start)

    assert best_result is not None and vectorized_result is not None
    return best_result, vectorized_result, naive_times, vectorized_times


# ---------------------------------------------------------------------------
# Experiment 1: math bowl (NumPy)
# ---------------------------------------------------------------------------


def sample_uniform_actions(
    rng: np.random.Generator, size: tuple[int, ...]
) -> np.ndarray:
    """Sample actions uniformly from the action box, as float32.

    :param rng: NumPy random generator (seeded for reproducibility)
    :param size: output shape, e.g. (DIM,) or (n_candidates, DIM)
    :return: uniformly sampled actions
    """
    return ACTION_LOW + (ACTION_HIGH - ACTION_LOW) * rng.random(
        size=size, dtype=np.float32
    )


def q_value(observation: np.ndarray, action: np.ndarray) -> float:
    """Q value stand-in: the same bowl as the CEM scripts.

    :param observation: current observation (unused by this stand-in)
    :param action: single action, shape (DIM,)
    :return: Q value (negative squared weighted distance to the center)
    """
    return -float(np.sum((WEIGHTS * (action - CENTER)) ** 2))


def q_value_batched(observation: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Same bowl as ``q_value``, evaluated on a whole batch of actions.

    :param observation: current observation (unused by this stand-in)
    :param actions: batch of actions, shape (n_candidates, DIM)
    :return: Q values, shape (n_candidates,)
    """
    return -np.sum((WEIGHTS * (actions - CENTER)) ** 2, axis=1)


def find_best_action_naive(
    observation: np.ndarray,
    n_candidates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Naive search: sample and evaluate one uniform candidate at a time.

    :param observation: current observation (fixed by the benchmark)
    :param n_candidates: number of uniform candidates to sample
    :param rng: NumPy random generator (seeded for reproducibility)
    :return: the sampled action with the highest Q value
    """
    best_q_value = -np.inf
    best_action = None
    for _ in range(n_candidates):
        candidate_action = rng.uniform(ACTION_LOW, ACTION_HIGH, size=(DIM,))
        candidate_q_value = q_value(observation, candidate_action)
        # Keep only the action that maximizes the q-value fn
        if candidate_q_value > best_q_value:
            best_q_value = candidate_q_value
            best_action = candidate_action
    assert best_action is not None
    return best_action


def find_best_action_vectorized(
    observation: np.ndarray,
    n_candidates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized search: sample all candidates at once, one batched call.

    :param observation: current observation (fixed by the benchmark)
    :param n_candidates: number of uniform candidates to sample
    :param rng: NumPy random generator (seeded for reproducibility)
    :return: the sampled action with the highest Q value
    """
    candidates = rng.uniform(ACTION_LOW, ACTION_HIGH, size=(n_candidates, DIM))
    q_values = q_value_batched(observation, candidates)
    return candidates[np.argmax(q_values)]


def benchmark_math() -> None:
    """Experiment 1: Q value is the anisotropic bowl (pure NumPy)."""
    observation = np.zeros(DIM)
    best_action, vectorized_action, naive_times, vectorized_times = run_both_arms(
        lambda: find_best_action_naive(
            observation, N_CANDIDATES, np.random.default_rng(SEED)
        ),
        lambda: find_best_action_vectorized(
            observation, N_CANDIDATES, np.random.default_rng(SEED)
        ),
    )
    assert np.array_equal(
        best_action, vectorized_action
    ), "the two implementations must sample and select the same best action"
    best_value = q_value(observation, best_action)
    naive_mean = float(np.mean(naive_times))
    vectorized_mean = float(np.mean(vectorized_times))
    print("find_best_action experiment 1: math bowl (NumPy)")
    print(f"problem       : anisotropic quadratic bowl, dim={DIM}, max 0.0 at c")
    print(
        f"settings      : {N_CANDIDATES} candidates/search, "
        f"uniform in [{ACTION_LOW}, {ACTION_HIGH}], seed={SEED}"
    )
    print(f"best value    : {best_value:.6f} (same for both implementations)")
    print(f"max |best-c|  : {float(np.abs(best_action - CENTER).max()):.6f}")
    print(
        f"naive time    : {naive_mean:.4f} s "
        f"(+/- {np.std(naive_times):.4f} s, {N_BENCH_RUNS} runs)"
    )
    print(
        f"vectorized    : {vectorized_mean:.4f} s "
        f"(+/- {np.std(vectorized_times):.4f} s, {N_BENCH_RUNS} runs, "
        f"~{naive_mean / vectorized_mean:.0f}x faster)"
    )


# ---------------------------------------------------------------------------
# Experiment 2: small PyTorch Q net
# ---------------------------------------------------------------------------


def make_q_net(seed: int) -> nn.Sequential:
    """Small randomly initialized Q net: (observation, action) -> scalar.

    :param seed: seed for the weight initialization
    :return: the network in eval mode
    """
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_UNITS),
        nn.ReLU(),
        nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
        nn.ReLU(),
        nn.Linear(HIDDEN_UNITS, 1),
    )
    return net.eval()


def q_net_forward(net: nn.Sequential, inputs: torch.Tensor) -> torch.Tensor:
    """Q values for a batch of (observation, action) inputs, no gradients.

    :param net: the Q network
    :param inputs: batch of (observation, action) rows, shape (n, INPUT_DIM)
    :return: Q values, shape (n,)
    """
    with torch.no_grad():
        return net(inputs).squeeze(-1)


def find_best_action_naive_torch(
    net: nn.Sequential,
    observation: torch.Tensor,
    n_candidates: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Naive search: one small forward pass per uniform candidate.

    :param net: the Q network
    :param observation: current observation (fixed by the benchmark)
    :param n_candidates: number of uniform candidates to sample
    :param rng: NumPy random generator (seeded for reproducibility)
    :return: (the sampled action with the highest Q value, that value)
    """
    best_q_value = -np.inf
    best_action = None
    for _ in range(n_candidates):
        candidate_action = sample_uniform_actions(rng, size=(DIM,))
        inputs = torch.cat((observation, torch.from_numpy(candidate_action)))
        candidate_q_value = float(q_net_forward(net, inputs.unsqueeze(0))[0])
        if candidate_q_value > best_q_value:
            best_q_value = candidate_q_value
            best_action = candidate_action
    assert best_action is not None
    return best_action, best_q_value


def find_best_action_vectorized_torch(
    net: nn.Sequential,
    observation: torch.Tensor,
    n_candidates: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Vectorized search: one batched forward pass over all candidates.

    :param net: the Q network
    :param observation: current observation (fixed by the benchmark)
    :param n_candidates: number of uniform candidates to sample
    :param rng: NumPy random generator (seeded for reproducibility)
    :return: (the sampled action with the highest Q value, that value)
    """
    candidates = sample_uniform_actions(rng, size=(n_candidates, DIM))
    inputs = torch.cat(
        (observation.expand(n_candidates, -1), torch.from_numpy(candidates)), dim=1
    )
    q_values = q_net_forward(net, inputs)
    best_index = int(torch.argmax(q_values))
    return candidates[best_index], float(q_values[best_index])


def benchmark_neural_net() -> None:
    """Experiment 2: Q value is a small randomly initialized PyTorch net."""
    net = make_q_net(SEED)
    observation = torch.zeros(DIM)
    best_result, vectorized_result, naive_times, vectorized_times = run_both_arms(
        lambda: find_best_action_naive_torch(
            net, observation, N_CANDIDATES, np.random.default_rng(SEED)
        ),
        lambda: find_best_action_vectorized_torch(
            net, observation, N_CANDIDATES, np.random.default_rng(SEED)
        ),
    )
    _best_action, best_value = best_result
    _, vectorized_value = vectorized_result
    # Batched vs per-candidate forward passes can differ by float32 kernel
    # noise, so compare the found values with a tight tolerance instead of
    # requiring the exact same action index.
    assert (
        abs(best_value - vectorized_value) < 1e-5
    ), "the two implementations must find the same best Q value"
    naive_mean = float(np.mean(naive_times))
    vectorized_mean = float(np.mean(vectorized_times))
    print("find_best_action experiment 2: small PyTorch Q net")
    print(
        f"q net         : {INPUT_DIM} -> {HIDDEN_UNITS} -> {HIDDEN_UNITS} -> 1, "
        f"random init (seed={SEED})"
    )
    print(
        f"settings      : {N_CANDIDATES} candidates/search, "
        f"uniform in [{ACTION_LOW}, {ACTION_HIGH}], seed={SEED}"
    )
    print(
        f"best value    : {best_value:.6f} (naive) / {vectorized_value:.6f} (vectorized)"
    )
    print(
        f"naive time    : {naive_mean:.4f} s "
        f"(+/- {np.std(naive_times):.4f} s, {N_BENCH_RUNS} runs)"
    )
    print(
        f"vectorized    : {vectorized_mean:.4f} s "
        f"(+/- {np.std(vectorized_times):.4f} s, {N_BENCH_RUNS} runs, "
        f"~{naive_mean / vectorized_mean:.0f}x faster)"
    )


def main() -> None:
    """Run both find_best_action experiments and print the results."""
    benchmark_math()
    print()
    benchmark_neural_net()


if __name__ == "__main__":
    main()
