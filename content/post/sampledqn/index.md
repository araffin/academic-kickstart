---
draft: true
title: "SampleDQN: The Missing RL Algorithm for Continuous Actions"
date: 2026-10-14
---

When I was writing my [RL103 blog post](../rl103) on how to start from the Deep Q-Network (DQN) algorithm and extend it little by little to arrive at the Soft Actor-Critic (SAC) algorithm, I realized that a simple intermediate algorithm was always mentioned but never properly studied.
An algorithm that naively samples DQN's $Q$-value to find its maximum.
This blog post is meant to fill this gap and see how far we can go with that simple algorithm.

Spoiler alert: with this very simple algorithm, you can go much further than I thought!

## Extending DQN to Continuous Actions: Again?

When going from the Deep Q-Network (DQN) algorithm to the Soft Actor-Critic (SAC) algorithm, one of the first steps is to extend DQN to continuous actions.

At the core of [DQN (see RL102 blog post)](../rl102), the goal is to find the action $a^\star$ that maximizes the current estimated $Q$-value, for a given state $s$.
In the case of discrete actions, this is easy: just enumerate all possible actions $a_i$ and select $a^\star = \mathop{\text{argmax}}_{a_i \in \mathcal{A}}{\ Q\_{\theta}(s, a)}$.
DQN even does that in one forward pass.
<!--In a single forward pass-->

For continuous actions, it becomes tricky because there is an infinite number of actions!
However, that doesn't mean we cannot deal with continuous actions.

In my [RL103 blog post](../rl103), I mention one alternative (restrict the $Q$-value function approximator) before presenting the most popular solution (DDPG), which is to train a second network $\pi_{\phi}$ that approximates the maximum.
I also left a small note mentioning a third alternative, "à la QT-Opt"[^qt-opt]: just sample the $Q$-value.
<!--Another alternative is to discretize but that's more taking the problem the other way around-->
<!--Note: in offline RL, some random sampling done and also used in model based RL -->

In many resources, including Sergey Levine's tutorial (see below), nothing additional is said about this solution.

<a href="https://youtu.be/Q-Qwjz8Zmh0?si=mHDiR4PJnLbDPiez&t=120">
  <img style="box-shadow: 0 10px 16px 0 rgba(0,0,0,0.2),0 6px 20px 0 rgba(0,0,0,0.19);" src="./img/cs_185_2.png"/>
</a>
<p style="font-size: 14pt; text-align:center;">Screenshot from
  Sergey Levine's 2018 lecture (CS 185/285 Deep Reinforcement Learning, Decision Making, and Control)
</p>

<!--screenshot from sergey levine lecture
Video: https://www.youtube.com/watch?v=Q-Qwjz8Zmh0 (https://youtu.be/Q-Qwjz8Zmh0?si=mHDiR4PJnLbDPiez&t=120)-->
<!--CS 185/285 Deep Reinforcement Learning, Decision Making, and Control (Spring 2026)
2026: https://youtu.be/lQaVa53pS-Q?si=oKfJxm3F42EbSr7W&t=4283 (1:11:21)
Slides: https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-8.pdf-->

After looking for papers that explore, compare, or benchmark this alternative, I only found related ideas[^qt-opt-successors] but not a clear study of this simple extension.
Even QT-Opt only presents a specialized version and no benchmark against alternatives.
This also translates into the fact that no reference implementation can be found in major RL libraries[^sbx].

That's why I decided to start investigating this family of algorithms I call SampleDQN, to see how it compares to widely studied algorithms like DDPG, SAC or TD3.

## An Impractical Useless Algorithm?

Before I started, I had some hypotheses about why it does not appear in any benchmark/paper:
- the idea is very simple and of course not novel (and therefore less flashy[^n-word])
- sampling the $Q$-value might not scale with the dimension of the action space (making the algorithm extremely slow)
- sampling the $Q$-value might be inefficient (need to sample many candidates to find the correct maximum)

Unfortunately, because I couldn't find any prior study[^litterature], I didn't have quantitative results to answer those hypotheses.

However, the simplicity is appealing, and the sampling mechanism could be combined with what SAC/TD3 are using.
It would also be refreshing to have a working algorithm without [37 implementation details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (yes, I'm looking at you PPO ;)).

<!--It would also allow to optimize multimodal value-->

## From DQN to SampleDQN

First, let's review DQN's internals, and see how to extend them to continuous actions.

We are interested in two main components:
1. The exploration mechanism: how to select actions during exploration to collect new data?
2. The update mechanism: how to find the maximum of the $Q$-network to perform the gradient update? (the TD backup $Q^{i+1}(s_t, a_t) = r_t + \gamma \cdot \max_{a'} Q^{i}(s_{t+1}, a')$)

### $Q$-network

<img style="width:100%" src="../rl102/img/target_net.svg"/>
<p style="font-size: 14pt; text-align:center;">
  DQN $Q$-network and target network.
</p>


The first thing to change is the $Q$-network itself.
Instead of having only one input ``q_net(state)`` and outputting a $Q$-value for each possible action (`q_value = q_net(state)[0]` for the first action for instance), it should now take directly the continuous action that is evaluated as input: ``q_value = q_net(state, action)``:

<img style="width:60%" src="./img/q_net_sac.svg"/>
<p style="font-size: 14pt; text-align:center;">
  $Q$-network for continuous actions (e.g. used in the SAC algorithm)
</p>

### Exploration

<img style="width:60%" src="../rl102/img/epsilon_greedy.svg"/>


During exploration, [DQN](https://github.com/araffin/rlss23-dqn-tutorial) follows an $\epsilon$-greedy exploration strategy.
It selects the action with the highest $Q$-value most of the time or samples a random action with probability $\epsilon$:

```python
def select_action(observation, ...) -> int:
  # Epsilon-greedy exploration
  if np.random.rand() < exploration_rate:
      # Random action
      action = action_space.sample()
  else:
      # Compute q values for all actions
      q_values = q_net(observation)
      # Greedy policy: select action with the highest q value
      action = q_values.argmax()
  return action
```

To make it work with continuous actions, we can at first sample actions randomly and keep the one with the highest $Q$-value:

```python
def find_best_action(observation, ...) -> np.ndarray:
  # Sample actions (here using a uniform distribution)
  best_q_value = -np.inf
  best_action = None
  for _ in range(n_candidates):
    # candidate_action = sample_action(action_space)
    candidate_action = np.random.uniform(action_low, action_high, size=(action_dim,))
    q_value = q_net(observation, candidate_action)
    # Keep only the action that maximizes the q-value fn
    if q_value > best_q_value:
      best_q_value = q_value
      best_action = candidate_action
  return best_action
```

Note: the current algorithm is very simple but also very inefficient! I'll show later (or in the appendix) how to have an optimized version of it using Jax and vectorization.

You can see below an animation of this approximation. As the number of sampled actions grows ($N \to \infty$), the approximation $\hat{q}_\text{max}$ gets closer and closer to the true maximum:

<video style="min-height: 500px" poster="./img/mpv-shot0005.jpg" controls src="./img/SampleDQN_uniform_sampling.mp4">
</video>
<p style="font-size: 14pt; text-align:center;">Illustration of Uniform sampling to approximate the maximum $q_\text{max}$ of $Q_\theta(s, a)$
</p>


Optionally, and similar to what DDPG/TD3 are using, we can add some noise to this selected action to improve exploration (OU noise/Gaussian noise):
```python
def select_action(observation, ...) -> np.ndarray:
  # Find the action that maximizes qf(obs, action)
  # by sampling different candidates
  best_action = find_best_action(observation, q_net, ...)
  # Sample some noise from a Gaussian distribution
  noise = np.random.normal(noise_mean, noise_std, size=(action_dim,))
  # Clip to action space limits
  return np.clip(best_action + noise, action_low, action_high)
```

The `select_action()` method is used when collecting data and filling the replay buffer:

```python
def collect_data(...) -> None:
  ...
  # Select noisy action
  action = select_action(observation, q_net, ...)
  # Step in the env
  next_observation, reward, terminated, truncated, _ = env.step(action)
  # Store the transition
  replay_buffer.store(observation, action, reward, next_observation, terminated)
  ...

```

<!--Note: compared to discrete actions, doing so already introduces a bit of noise-->
<!--TODO: same as DQN/SAC add an algorithm image-->

### Gradient Update

<!--same same but with target net, can re-use the `find_best_q_value()` from before.-->

As a reminder, here is the DQN gradient update step.
After sampling from the replay buffer a minibatch, we compute the next best $Q$-value using the target network, create the TD-0 target ($r_t + \gamma \cdot \max_{a'} Q_{\text{target}}(s_{t+1}, a')$) and finally compute the regression loss:


```python
def gradient_step(...) -> None:
    ...
    # Sample a minibatch from the replay buffer
    replay_data = replay_buffer.sample(batch_size)
    with th.no_grad():
        # Compute the next Q-values using the target network
        next_q_values = q_net_target(replay_data.next_observations)
        # Follow greedy policy: use the one with the highest value
        next_q_values, _ = next_q_values.max(dim=1)
        # 1-step TD target
        should_bootstrap = (1 - replay_data.terminateds)
        target_q_values = replay_data.rewards + should_bootstrap  * gamma * next_q_values

    # Get current Q-value estimates
    current_q_values = q_net(replay_data.observations)
    # Retrieve the q-values for the actions from the replay buffer
    current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())
    # Compute regression loss
    loss = ((current_q_values - target_q_values)**2).mean()
    ...
```

<!--With SampleDQN:

```python
def gradient_step(...) -> None:
    ...
    # Sample a minibatch from the replay buffer
    replay_data = replay_buffer.sample(batch_size)
    with th.no_grad():
        # Compute the next Q-values using the target network
        # Find the next target q-value with the highest value (max q(s_{t+1}, a'))
        next_best_actions = find_best_action(replay_data.next_observations, q_net_target, ...)
        next_q_values = q_net_target(replay_data.next_observations, next_best_actions)
        # 1-step TD target
        should_bootstrap = (1 - replay_data.terminateds)
        target_q_values = replay_data.rewards + should_bootstrap  * gamma * next_q_values

    # Get current Q-value estimates
    current_q_values = q_net(replay_data.observations, replay_data.actions)
    # Compute regression loss
    loss = ((current_q_values - target_q_values)**2).mean()
    ...
```-->

To adapt DQN's gradient update for SampleDQN, the process is similar to what we did for the exploration part.
We replace the maximum over the actions with a `find_best_q_value()` (or equivalent `find_best_action()`) and use it on the target $Q$-network this time.

Here's the diff between the two `gradient_step` implementations, highlighting what changes from DQN to SampleDQN:

```diff
 def gradient_step(...) -> None:
     ...
     # Sample a minibatch from the replay buffer
     replay_data = replay_buffer.sample(batch_size)
     with th.no_grad():
         # Compute the next Q-values using the target network
-        # Follow greedy policy: use the one with the highest value
-        next_q_values = q_net_target(replay_data.next_observations)
-        next_q_values, _ = next_q_values.max(dim=1)
+        # Find the next target q-value with the highest value (max q(s_{t+1}, a'))
+        next_best_actions = find_best_action(replay_data.next_observations, q_net_target, ...)
+        next_q_values = q_net_target(replay_data.next_observations, next_best_actions)
         # 1-step TD target
         should_bootstrap = (1 - replay_data.terminateds)
         target_q_values = replay_data.rewards + should_bootstrap  * gamma * next_q_values
 
     # Get current Q-value estimates
-    current_q_values = q_net(replay_data.observations)
-    # Retrieve the q-values for the actions from the replay buffer
-    current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())
+    current_q_values = q_net(replay_data.observations, replay_data.actions)
     # Compute regression loss
     loss = ((current_q_values - target_q_values)**2).mean()
     ...
```

Note: `find_best_action(...)` and computing `next_q_values` can be combined in a single `find_max_target_q(...)` step for efficiency (see appendix).

And... that's all that is needed to extend DQN to continuous actions.

## Hyperparameters

The main new hyperparameters/design choices introduced by this extension are:
- What sampling function to use during exploration/gradient update: uniform sampling, cross-entropy method (CEM), ...?
- How many candidates to sample during exploration/update? The more we sample, the closer to the true maximum but also the slower the runtime.
- What type of action noise and its magnitude: Gaussian, Ornstein–Uhlenbeck?

Depending on the sampling method, there could also be additional hyperparameters like the number of iterations for CEM.

Finally, because I want to compare SampleDQN to SAC/TD3, I will also add the number of critics as a hyperparameter.
For reference, the "twin" critics introduced in TD3 are meant to reduce the overestimation bias of the $Q$-value by taking the minimum over two different $Q$-networks: `next_q_values = th.min(target_q1, target_q2)`.

<video controls poster="./img/QOverestimation.jpg" src="./img/QOverestimation.mp4">
</video>
<p style="font-size: 14pt; text-align:center;">
  An animation of the overestimation and extrapolation error and how TD3 tries to reduce it.
</p>

Because it is both simple and has been shown to have a great impact on performance (it is currently used by SAC/TD3 and their successors), I included it in my SampleDQN implementation.

<!--TODO: explain how the hyperparameters were optimized-->

## (Noisy) Cross Entropy Method (CEM)

As I mentioned it earlier, the Cross Entropy Method (CEM) is a more advanced algorithm to sample the $Q$-value function and find the action that maximizes it.
Instead of sampling uniformly, CEM adapts a Gaussian distribution over time.
This distribution represents the current belief where is the maximum.

In the context of this blog post, CEM is another method to sample the $Q$-value to find the best action.
It can be interchanged with uniform (random) sampling.

<!--In the first iteration, the variance of this underlying Gaussian is usually large (with respect to the search space), and the more confident CEM gets, the smaller the variance.-->

You can find below an illustration of CEM:

<video poster="./img/mpv-shot0001.jpg" style="min-height: 500px" controls src="./img/SampleDQN_cem_sampling.mp4">
</video>
<p style="font-size: 14pt; text-align:center;">Illustration of Cross Entropy Method (CEM) to approximate the maximum of $Q_\theta(s, a)$ ($q_\text{max}$)
</p>

CEM algorithm is simple but effective.
For each iteration:
1. It samples $n$ candidates according to its current Gaussian distribution (in the video $n=25$)
2. After evaluating the candidates, CEM keeps the top $m$ candidates to compute the new sampling distribution (in the video $m=8$)

<!--TODO add citation to noisy CEM paper-->
To avoid a premature collapse of the variance (and therefore an early convergence), it is common to add a bit of noise to the variance and reduce it over the iterations.

Now that we have the base, let's see how SampleDQN compares to SAC and TD3 on continuous control benchmarks.

<!--Sign of life on the pendulum-->

## Benchmark

<!--MuJoCo for a start, maybe Newton/IsaacLab/MJLab later-->
To make it easier to compare to published results, I will focus here on the MuJoCo locomotion benchmark.

<!--TODO: small description + video of the 5 tasks (+ humanoid?)-->


## Testing the Assumptions

After running hyperparameter optimization to have a working algorithm, we can have a look at the results and test our hypothesis.

### What maximum does it find?

First, we can compare the best action found by sampling to the best action selected by a trained actor network.
For that, I trained a SAC agent and then compared the greedy action found by the actor network and sampling.
I also compared the $Q$-value of those actions.
You can find below a small excerpt:
<!--TODO: Q-value image ant re-run-->

Looking at the result, the sampling approach find action with higher $Q$-values than the ones selected by the actor (even in the case of uniform sampling?).
In fact, it the search can be too powerful and overfit the $Q$-value function (it will find the small "bumps" in the target $Q$-value), similar to what DDPG suffers highlighted in the TD3 paper.

The good news is that there exists an easy solution: increasing the ensemble size (and taking the min) to reduce over-estimation.
Another solution is to reduce the search power of the sampling methods during training: we can limit the number of candidates or limit the number of iterations (in the case of CEM).

is it powerful enough to find the max?
yes!
actually it can be too powerful...
like TD3, it needs a mechanism to avoid overfitting to the small bumps in the target $Q$-value: multiple $Q$-networks!
(not too costly)

## Is it slow?

Now, let's look at the runtime.
<!--Note: gif "baby driver" was he slow?-->

With the fast Jax implementation and tuned hyperparameters (see appendix for vectorizing search), SampleDQN is not slow.
In fact, its runtime is in the same order of magnitude as the one of SAC.

If implemented with Jax (took some iterations, without a coding agent), it's actually (and surprisingly) competitive (given some optimizations).

## Does it scale?

Can it handle more dimensions?

enough so far (quadruped, ant, humanoid robot, that's already enough for most applications).
Maybe not for massive simulations, need to see...

## Is it good?

Last but not least, we can now have a look at the performance.
<!--TODO: add combining learning curve-->

This was very suprising to me.
The performance is on-par with SAC/TD3.
So despite being simple, SampleDQN yields promising results (given correct hyperparameters and optimization).

On par with SAC/TD3! (at least on MuJoCo)
but that's already surprising


## What's next?

Hybrid algorithms (already a bit studied?), learned an actor to make the algorithm faster (cheaper than backpropagating through $Q$-value), exploit the multimodality (multiple strategies?)?


## Citation

```
@article{raffin2026sampledqn,
  title   = "SampleDQN: The Missing RL Algorithm for Continuous Actions",
  author  = "Raffin, Antonin",
  journal = "araffin.github.io",
  year    = "2026",
  month   = "Nov",
  url     = "https://araffin.github.io/post/sampledqn/"
}
```

<!--## Acknowledgement

I would like to thank Anssi and Alison for their feedback =).

All the graphics were made using [excalidraw](https://excalidraw.com/), [manimgx](https://manimgx.academa.ai/) and [latex-to-svg](https://viereck.ch/latex-to-svg/).-->


### Did you find this post helpful? Consider sharing it 🙌

## Appendix: Reporting Optimization Cost (Martha White)

detail what the hyperparameters are
- number of sampled actions (exploration/gradient update)
- number of $Q$-values
- batch size
- learning rate
- Polyak coefficient
- action noise
- NoisyCEM params

### Appendix: Vectorizing Uniform Sampling

The naive `find_best_action()` evaluates the candidates one at a time: $N$ Python loop iterations, $N$ calls to the $Q$-network.
Even with a small network, this is slow.

The trick is to vectorize the search: sample all candidates at once and evaluate them in a single batched forward pass:

```python
def find_best_action(observation, ...) -> np.ndarray:
  # Sample all the candidates at once (uniform distribution)
  # shape: (n_candidates, action_dim)
  candidates = sample_uniform(action_low, action_high, size=(n_candidates, action_dim))
  # Build the (observation, action) input for every candidate
  # shape: (n_candidates, observation_dim + action_dim)
  inputs = th.cat((observation.expand(n_candidates, -1), candidates), dim=1)
  # Evaluate all the candidates in a single batched forward pass
  # shape: (n_candidates,)
  q_values = q_net(inputs).squeeze(dim=-1)
  # Keep only the action that maximizes the q-value fn
  # shape: (action_dim,)
  return candidates[q_values.argmax()]
```

Same candidates, same best action, but one batched forward pass instead of $N$ small ones.
Here is how much it helps (10,000 candidates per search, 10 runs):

| $Q$-value function | naive (one at a time) | vectorized (batched) |
|---|---|---|
| simple math function | 0.0344 s ± 0.0012 | **0.0024 s ± 0.0005** (~14×) |
| small $Q$-network (32 → 64 → 64 → 1) | 0.2420 s ± 0.0054 | **0.0037 s ± 0.0024** (~66×) |

The more expensive a single $Q$-value evaluation is, the larger the gain.
The fast CEM implementation in the appendix uses the same trick.

## Appendix: Vectorizing CEM

The fast implementation of CEM in Jax looks like this:

```python
import jax
import jax.numpy as jnp

@partial(jax.jit, static_argnames=["n_sampled_actions", "action_dim", "n_top", "n_iterations"])
def find_best_actions_cem(
    qf_state,
    observations,
    key,
    n_sampled_actions: int,
    action_dim: int,
    n_top: int,
    n_iterations: int,
    initial_variance: float,
):
    """
    Cross Entropy Method (CEM)
    """
    best_actions = jnp.zeros((observations.shape[0], action_dim))
    best_actions_cov = jnp.ones_like(best_actions) * initial_variance

    carry = {
        "best_actions": best_actions,
        "best_actions_cov": best_actions_cov,
        "key": key,
    }

    def one_update(i: int, carry: dict[str, Any]) -> dict[str, Any]:
        key, new_key = jax.random.split(carry["key"], 2)
        # Sample from a Gaussian dist with mean=0.0, std=1.0
        deltas = jax.random.normal(key, shape=(observations.shape[0], n_sampled_actions, action_dim))
        # Scale by std
        noise = deltas * jnp.expand_dims(jnp.sqrt(carry["best_actions_cov"]), axis=1)
        # Shift by the mean of the previous best actions
        actions = jnp.expand_dims(carry["best_actions"], axis=1) + noise
        # Repeat observations to compute all values in a single forward pass
        repeated_obs = jnp.repeat(jnp.expand_dims(observations, axis=1), n_sampled_actions, axis=1)
        # Shape is (n_critics, batch_size, n_repeated_actions, 1)
        qf_values = qf_state.apply_fn(
            qf_state.params,
            repeated_obs,
            jnp.clip(actions, -1.0, 1.0),
        )
        # Twin network: take the min between q-networks
        qf_values = jnp.min(qf_values, axis=0)

        # Keep only the top performing candidates for update
        # Shape is (batch_size, n_top, 1)
        actions_indices = jnp.argsort(qf_values, axis=1, descending=True)[:, :n_top, :]
        # Shape (batch_size, n_top, action_dim)
        best_actions = jnp.take_along_axis(actions, actions_indices, axis=1)

        # Update centroid: barycenter of the best candidates
        return {
            "best_actions": best_actions.mean(axis=1),
            "best_actions_cov": best_actions.var(axis=1),
            "key": new_key,
        }

    update_carry = jax.lax.fori_loop(0, n_iterations, one_update, carry)
    best_actions = update_carry["best_actions"]

    # shape (batch_size, action_dim)
    return jnp.clip(best_actions, -1.0, 1.0)
```

Using the just-in-time (JIT) compiler together with a single forward pass (using the repeated action trick: `repeated_obs = jnp.repeat(jnp.expand_dims(observations, axis=1), n_sampled_actions, axis=1)`) makes it several orders of magnitude faster than the naive CEM implementation.

As a first intuition about the gap, the same CEM algorithm was benchmarked on a simple 16-dimensional test function (10,000 candidates per iteration, 30 iterations, i.e. 300,000 objective evaluations):

| | naive (NumPy, one candidate at a time) | optimized (JAX, jit + vmap) |
|---|---|---|
| CEM loop (10 runs) | 1.805 s ± 0.019 s | **0.086 s ± 0.015 s** (~21×) |


## Footnotes

[^qt-opt]: [QT-Opt](https://arxiv.org/abs/1806.10293)
[^qt-opt-successors]: TBA
[^n-word]: And it would have been rejected for "lack of novelty" despite the insights it could provide.
[^sbx]: Well now, you have an implementation in [SBX](https://github.com/araffin/sbx)
[^litterature]: if you know any prior study that fills that gap, feel free to reach out!
[^offlineRL]: As mentioned in the updated slides (2026) of Levine's course, this is a technique often used in offline RL, but understudied in online RL:
<a href="https://youtu.be/lQaVa53pS-Q?si=oKfJxm3F42EbSr7W&t=4283">
  <img style="box-shadow: 0 10px 16px 0 rgba(0,0,0,0.2),0 6px 20px 0 rgba(0,0,0,0.19);" src="./img/cs_185_4.png"/>
</a>

<!--Note: in offline RL, some random sampling done -->
