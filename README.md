# Archer

A reinforcement learning project that progresses from a one-shot bandit with manual policy gradients to a weather-dependent neural policy trained with multi-step REINFORCE. Both examples learn through sampled actions and observed rewards.

| Example | Environment | Policy |
| --- | --- | --- |
| One-shot Archer | One state, nine shooting angles, one decision per episode | Directly optimized softmax logits in plain Python |
| Weather Archer | Windy and clear states, nine shooting angles plus wait, 50 decisions per episode | A small PyTorch network using returns-to-go and historical baselines |

The weather policy learns to wait while windy and choose a rewarding angle while clear. Waiting and unsuccessful windy shots both earn zero immediately, so the learner must account for future rewards and the episode's limited number of decisions.

## Run the one-shot bandit

The original bandit requires Python 3. No third-party packages are needed for that version.

```bash
python3 archer.py
```

The script evaluates the initial policy, trains for 10,000 shots, and evaluates the trained policy. It prints training progress every 1,000 shots and compares the initial and final probabilities and logits.

Change the learning rate, training and evaluation episode counts, or random seed in `main()` in `archer.py`. Set `use_baseline = False` there to compare with the original baseline-free version. Starting logits are configured with `INITIAL_LOGITS` in `policy.py`.

## Bandit environment and policy

- One state and nine discrete actions, indexed 0 through 8.
- Each shot ends an episode and produces a deterministic reward between 0 and 1.
- The learner observes only the reward returned for its sampled action.
- Nine trainable logits define a softmax policy, initially uniform.

The environment contains the reward table, but training and evaluation access rewards only through `env.step(action)`. The best action is not hardcoded into the learner.

## Bandit learning rule

Since each episode contains one shot, the episode return equals its observed reward. With the baseline enabled, each shot is compared with the mean reward from all previous training shots. This difference is the sampled advantage:

```text
advantage = reward - baseline
gradient[i] = advantage * (indicator(i == sampled_action) - probability[i])
logit[i] += learning_rate * gradient[i]
```

The indicator is 1 for the sampled action and 0 otherwise. Probabilities are recorded before the update. All nine gradients are calculated from that same distribution, then applied using gradient ascent.

Above-baseline rewards reinforce the selected action; below-baseline rewards discourage it. The baseline starts at zero for the first shot. After learning from a shot, the running average is updated for the next shot:

```text
baseline += (reward - baseline) / episode_number
```

Using only previous rewards keeps the baseline independent of the current sampled action. The baseline uses observed rewards only; it does not access the reward table. As the policy changes, this historical average can lag the current policy's expected reward.

Subtracting an action-independent baseline leaves the expected policy gradient unchanged. A useful baseline can reduce gradient variance, but does not guarantee faster learning on every run. With `use_baseline = False`, the baseline stays at zero and the advantage equals the raw reward.

This version uses one sample per update, with no critic or PPO clipping. Reported training and evaluation averages always use raw rewards.

## Bandit example results

With the baseline enabled, seed 42, learning rate 0.1, 10,000 training shots, and 10,000 evaluation shots before and after training:

| Metric | Before training | After training |
| --- | ---: | ---: |
| Sampled average reward | 0.3690 | 0.8993 |
| Probability of a6 (index 5) | 11.11% | 99.78% |

These are sampled measurements. Training outcomes vary with the random seed and settings.

## Bandit baseline comparison

```bash
python3 benchmark.py --seeds 100 --episodes 10000 --learning-rate 0.1
```

This runs the existing trainer once per setting for each seed, preserving its baseline history. Checkpoint evaluations use a separate environment and random stream so they do not affect training. Both settings start from the same logits and paired training seeds.

Per-seed checkpoint measurements and aggregate statistics are saved in `results/baseline_comparison/runs.csv` and `summary.json`. Adding `--plot` also creates a chart; this optional plotting step requires matplotlib. Training and the numerical benchmark need only the standard library.

To regenerate the chart using the project's virtual environment:

```bash
.venv/bin/python -m pip install matplotlib
.venv/bin/python benchmark.py --seeds 100 --episodes 10000 --learning-rate 0.1 --plot
```

Create the virtual environment with `python3 -m venv .venv` first if it does not exist.

The recorded [100-seed comparison](results/baseline_comparison/report.md) found more consistent early learning with the baseline, but no clear difference in final mean reward after 10,000 shots. This applies to the tested environment and settings.

## Weather environment and neural-network policy

The weather extension adds two weather states and a tenth action, wait. `weather_env.py` implements the environment: shooting while windy gives zero reward, consumes a decision, and stays windy; waiting gives zero reward and clears the weather; shooting while clear earns the angle's reward and has a 10% chance of making the next state windy. Episodes start windy and end after 50 decisions by default, counting waits. Call `reset()` explicitly before taking another step after an episode ends.

`weather_policy.py` implements a small neural network: two weather features, a hidden layer with 16 units, and ten output logits. Windy is encoded as `[1, 0]`, and clear as `[0, 1]`. Its initial action probabilities are uniform in both states.

The original bandit needs no packages. The new neural-network policy uses PyTorch:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-weather.txt
.venv/bin/python weather_policy.py
```

`policy.sample_action(state)` returns an action index and its log-probability tensor. PyTorch's [Categorical distribution](https://docs.pytorch.org/docs/2.16/distributions.html#torch.distributions.categorical.Categorical) handles normalization, sampling, and log-probabilities from the logits. The log-probability remains connected to the network for backpropagation. `policy.probabilities(state)` is an inspection helper, not the training path.

### Multi-step neural-network training

The weather environment, neural-network policy, episode collector, and return calculation are implemented. `collect_episode(env, policy)` records states, actions, rewards, and differentiable log-probabilities until the episode ends, keeping the policy fixed throughout collection. `returns_to_go(rewards)` calculates a current-plus-future reward sum for every recorded decision by accumulating rewards backward through the episode.

Run the full training example:

```bash
.venv/bin/python weather_train.py
```

The default run trains for 2,000 episodes of 50 decisions with Adam and learning rate 0.003. It prints sampled evaluation rewards before and after training, progress every 100 episodes, and both weather states' action probabilities. Change the settings in `main()` to experiment.

Waiting has reward zero, but enables future rewards. Each training iteration:

1. Collects a complete episode with unchanged policy weights.
2. Calculates each decision's return: the sum of rewards from that decision to the end of the episode, without discounting.
3. Subtracts a baseline estimated from earlier episodes to obtain an advantage.
4. Constructs the loss `-(log_probabilities * advantages).mean()`.
5. Calls `zero_grad()`, `backward()`, and `step()` to update the network once.
6. Adds the observed returns to the baseline's running averages for future episodes.

The loss has a minus sign because PyTorch optimizers minimize a loss; we want to increase the reward-weighted log-probability objective. Averaging across the fixed 50-decision horizon scales its gradient by a constant. Returns and baselines are treated as fixed feedback, not differentiated. There is no PPO clipping, entropy bonus, or learned critic.

For a three-decision example episode:

| Decision | Immediate reward | Return from that decision onward |
| --- | ---: | ---: |
| Windy: wait | 0.0 | 1.8 |
| Clear: shoot | 0.9 | 1.8 |
| Clear: shoot, episode ends | 0.9 | 0.9 |

Average reward per decision is `1.8 / 3 = 0.6`, including the wait. This is a reporting metric. The training baseline instead compares a decision's return with a typical future return estimated from earlier episodes. That allows waiting to receive credit for later rewards.

For fixed-length episodes, remaining time also affects expected future return. `ReturnBaseline` therefore maintains a separate running average for each `(weather, decision position)` pair, initialized at zero for unseen pairs. This compares early decisions with early decisions, rather than with decisions near the end. All advantages for an episode use the old baselines; the running averages update only after the policy update.

The policy still receives only the two weather features. Decision position is used only for baseline bookkeeping. These averages are historical estimates and can lag the changing policy; they are not exact value functions.

Evaluation preserves the Python and CPU PyTorch random streams and does not update the network. Rewards are obtained only through environment interactions; the learner never consults the full reward table or a hardcoded best action.

With seed 42 and the default settings, a verified run produced:

| Metric | Before training | After training |
| --- | ---: | ---: |
| Sampled reward per decision | 0.1590 | 0.7937 |
| Probability of waiting while windy | 10.00% | 98.58% |
| Probability of a6 while clear | 10.00% | 98.48% |

Unlike the one-shot bandit, reward per decision includes waiting's zero reward and the episode starts windy. A well-trained weather policy therefore should not be expected to earn 0.9 per decision. Results vary with seeds and weather transitions.

Run the environment's transition, validation, and episode-boundary tests with:

```bash
python3 -m unittest -v test_weather_env
```

Run both the environment and neural-training tests with:

```bash
.venv/bin/python -m unittest -v test_weather_env test_weather_train
```

## Files

- `env.py`: the one-shot archer environment.
- `policy.py`: logits, numerically stable softmax, and action sampling.
- `archer.py`: sampled evaluation, manual REINFORCE gradients, and training.
- `benchmark.py`: paired comparisons across random seeds, with optional plotting.
- `weather_env.py`: the two-state, multi-step shooting and waiting environment.
- `weather_policy.py`: PyTorch policy and action sampling for the weather exercise.
- `weather_train.py`: episode collection, returns-to-go, historical baselines, neural-policy updates, and evaluation.
- `requirements-weather.txt`: the optional weather policy's PyTorch dependency.
- `test_weather_env.py`: reward, transition, validation, and episode-boundary tests.
- `test_weather_train.py`: return calculation, baseline timing, gradient updates, collection, and evaluation tests.
