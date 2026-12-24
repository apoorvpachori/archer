# Archer

A reinforcement learning project that progresses from a one-shot bandit with manual policy gradients to a weather-dependent neural policy trained with REINFORCE and then PPO-Clip. Both examples learn through sampled actions and observed rewards.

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

`policy.sample_action(state)` returns an action index and its log-probability tensor. PyTorch's [Categorical distribution](https://docs.pytorch.org/docs/2.16/distributions.html#torch.distributions.categorical.Categorical) handles normalization, sampling, and log-probabilities from the logits. With gradient recording enabled, this tensor remains connected to the network for a REINFORCE update. In reuse mode, collection instead runs without gradient recording: old probabilities become fixed reference data, and fresh differentiable log-probabilities are calculated for each training pass. `policy.probabilities(state)` is an inspection helper, not the training path.

### Multi-step neural-network training

The weather environment, neural-network policy, episode collector, and return calculation are implemented. `collect_episode(env, policy)` records states, actions, rewards, and log-probabilities until the episode ends, keeping the policy fixed throughout collection. `returns_to_go(rewards)` calculates a current-plus-future reward sum for every recorded decision by accumulating rewards backward through the episode.

Run the full training example:

```bash
.venv/bin/python weather_train.py
```

The default run collects 2,000 episodes of 50 decisions with Adam, learning rate 0.003, `batch_size = 16`, `update_epochs = 4`, and `clip_epsilon = 0.2`. Here batch size counts complete episodes: each full batch contains 800 decisions. It is reused for four full-batch optimizer updates with the PPO-Clip objective before collecting fresh experience. That gives 125 batches and 500 updates, using the same 2,000 episodes.

Set `clip_epsilon = None` in `main()` to compare with unclipped ratio reuse. Set `update_epochs = 1` to restore the original batched REINFORCE path, where clipping is unused. Set both `batch_size = 1` and `update_epochs = 1` to restore per-episode REINFORCE. The original `update_from_batch` and `update_from_episode` helpers remain available for comparison.

Episodes are collected sequentially; batching describes when we update the network, not whether collection runs in parallel. The policy still receives weather as input and has the same network architecture. `action_log_probabilities(states, actions)` rescores recorded state/action pairs together in a fresh network pass, without sampling actions. The script prints sampled evaluation rewards before and after training, progress at batch boundaries, optimizer-update counts, and both weather states' action probabilities.

Waiting has reward zero, but enables future rewards. With `update_epochs > 1`, each training cycle:

1. Collects a batch with unchanged policy weights and no gradient recording.
2. Calculates returns separately within each episode, then advantages using baselines from earlier batches. Returns never cross episode boundaries.
3. Saves detached copies of the original log-probabilities and fixed advantages once, before any updates.
4. Repeats the following for each update epoch: rescore the recorded actions with the current network, calculate probability ratios, construct the averaged loss, and call `zero_grad()`, `backward()`, and `step()`.
5. Updates the baseline from those observed returns once, after all optimizer steps. Reusing an episode four times does not count it as four new observations.
6. Discards the batch and collects fresh episodes under the updated policy.

The unclipped objective uses:

```text
ratio = exp(current_log_probability - original_log_probability)
      = current_probability / original_probability
loss = -(ratio * fixed_advantage).mean()
```

The code averages each episode's decision losses, then averages over episodes. With fixed-length episodes, this equals averaging all 800 decisions. Only the current log-probabilities receive gradients. Every optimizer step gets a fresh forward pass and graph; the original collection graph is never reused. Ratios start at approximately one on the first pass and can move away from one after weight updates. The first ratio-gradient update matches REINFORCE at the collection policy, which is covered by a test.

The minus sign makes a minimizing optimizer increase the objective. Each decision keeps its own return and advantage; those values stay fixed for all updates on that batch. Averaging the losses averages the gradients rather than multiplying their strength by batch size. For `update_epochs = 1`, the existing REINFORCE loss remains `-(log_probabilities * advantages).mean()`.

### PPO clipping

Without clipping, repeatedly increasing a good recorded action's probability keeps increasing its training score, even as the policy moves far from the one that collected the batch. PPO-Clip removes that extra incentive beyond a chosen relative change:

```python
ordinary = ratios * advantages
clipped = ratios.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages
scores = torch.minimum(ordinary, clipped)
loss = -scores.mean()
```

With `clip_epsilon = 0.2`, the reference ratio range is `[0.8, 1.2]`. Consider two recorded actions:

| Advantage | Current ratio | Ordinary score | Clipped score | Selected score |
| --- | ---: | ---: | ---: | ---: |
| +0.5 (better than baseline) | 1.4 | 0.7 | 0.6 | 0.6 |
| -0.5 (worse than baseline) | 0.6 | -0.3 | -0.4 | -0.4 |

For the good action, increasing its ratio beyond 1.2 gives no additional benefit from this sample. For the bad action, decreasing its ratio below 0.8 gives no additional benefit. If the old probability was 10%, those thresholds correspond to 12% and 8%, relative to the same original collection policy throughout all four updates. Taking the minimum preserves the penalty for moving in the wrong direction; simply using the clamped ratio would lose that behavior.

Clipping changes the objective, not the policy's actual probabilities. Other samples, shared network weights, and optimizer momentum can still move ratios outside the range. This is why the script also reports the final ratio range and the fraction of recorded decisions outside it (`ratio_outside_fraction`). That fraction is a diagnostic, not a guarantee or a count of every sample whose objective is flat. See OpenAI's [PPO explanation](https://github.com/openai/spinningup/blob/master/docs/algorithms/ppo.rst) for the objective and its limits.

This implements PPO-Clip's policy objective with our existing historical baseline and full-batch updates. There is no learned critic, GAE, entropy bonus, or KL-based early stopping. The ratio compares action probabilities; it does not make old state visits and future returns identical to new-policy experience. Reuse is limited to the configured update epochs, followed by fresh collection. More reuse can overfit stale data or destabilize training, and clipping does not guarantee a better result on every run. A non-finite ratio or loss raises an error before that optimizer step. A final partial batch is also trained.

For a three-decision example episode:

| Decision | Immediate reward | Return from that decision onward |
| --- | ---: | ---: |
| Windy: wait | 0.0 | 1.8 |
| Clear: shoot | 0.9 | 1.8 |
| Clear: shoot, episode ends | 0.9 | 0.9 |

Average reward per decision is `1.8 / 3 = 0.6`, including the wait. This is a reporting metric. The training baseline instead compares a decision's return with a typical future return estimated from earlier episodes. That allows waiting to receive credit for later rewards.

For fixed-length episodes, remaining time also affects expected future return. `ReturnBaseline` therefore maintains a separate running average for each `(weather, decision position)` pair, initialized at zero for unseen pairs. This compares early decisions with early decisions, rather than with decisions near the end. Advantages are frozen across all training passes on a batch, and the running averages update only after the last pass.

The policy still receives only the two weather features. Decision position is used only for baseline bookkeeping. These averages are historical estimates and can lag the changing policy; they are not exact value functions.

Evaluation preserves the Python and CPU PyTorch random streams and does not update the network. Rewards are obtained only through environment interactions; the learner never consults the full reward table or a hardcoded best action.

With seed 42, learning rate 0.003, and the same budget of 2,000 episodes, verified demonstration runs produced:

| Metric | REINFORCE, batch 1 | REINFORCE, batch 16 | Ratio reuse, batch 16 |
| --- | ---: | ---: | ---: |
| Update epochs per batch | 1 | 1 | 4 |
| Optimizer updates | 2,000 | 125 | 500 |
| Sampled reward per decision before training | 0.1590 | 0.1590 | 0.1590 |
| Sampled reward per decision after training | 0.7937 | 0.7244 | 0.7934 |
| Probability of waiting while windy after training | 98.58% | 68.34% | 97.67% |
| Probability of a6 while clear after training | 98.48% | 88.81% | 98.52% |

The default PPO-Clip run (`clip_epsilon = 0.2`, batch 16, four epochs) also reached 0.7934 sampled reward per decision, 97.67% windy wait probability, and 98.52% clear a6 probability. These match the unclipped run at the displayed precision. With these conservative settings, clipping does not demonstrate an improvement; the tests separately exercise ratios outside the clipping range to verify its effect.

These are single-seed demonstrations, not a multi-seed comparison or proof that reuse always helps. The ratio version makes more optimizer steps on the same collected experiences and uses additional training computation. Equal episode budgets and equal update budgets are different comparisons. Ratios and clipping do not guarantee that an old batch accurately predicts the updated policy's performance; fresh sampled evaluation is still necessary.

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
- `weather_policy.py`: PyTorch policy, action sampling, and fresh log-probabilities for recorded actions.
- `weather_train.py`: collection, returns-to-go, historical baselines, REINFORCE, ratio-based batch reuse, optional PPO clipping, and evaluation.
- `requirements-weather.txt`: the optional weather policy's PyTorch dependency.
- `test_weather_env.py`: reward, transition, validation, and episode-boundary tests.
- `test_weather_train.py`: returns, fixed references and advantages, fresh gradients, clipping scores and gradients for both advantage signs, update counts, partial batches, collection, and evaluation tests.
