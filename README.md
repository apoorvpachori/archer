# Archer

A small reinforcement learning project implementing vanilla REINFORCE in plain Python. An archer learns which of nine actions to choose by sampling shots and observing their rewards.

## Run

Requires Python 3. No third-party packages are needed.

```bash
python3 archer.py
```

The script evaluates the initial policy, trains for 10,000 shots, and evaluates the trained policy. It prints training progress every 1,000 shots and compares the initial and final probabilities and logits.

Change the learning rate, training and evaluation episode counts, or random seed in `main()` in `archer.py`. Starting logits are configured with `INITIAL_LOGITS` in `policy.py`.

## Environment and policy

- One state and nine discrete actions, indexed 0 through 8.
- Each shot ends an episode and produces a deterministic reward between 0 and 1.
- The learner observes only the reward returned for its sampled action.
- Nine trainable logits define a softmax policy, initially uniform.

The environment contains the reward table, but training and evaluation access rewards only through `env.step(action)`. The best action is not hardcoded into the learner.

## Learning rule

Since each episode contains one shot, the episode return equals its observed reward. After each shot, the REINFORCE gradient estimate for logit `i` is:

```text
gradient[i] = reward * (indicator(i == sampled_action) - probability[i])
logit[i] += learning_rate * gradient[i]
```

The indicator is 1 for the sampled action and 0 otherwise. Probabilities are recorded before the update. All nine gradients are calculated from that same distribution, then applied using gradient ascent.

This version uses one sample per update, with no baseline, critic, or PPO clipping.

## Example results

With seed 42, learning rate 0.1, 10,000 training shots, and 10,000 evaluation shots before and after training:

| Metric | Before training | After training |
| --- | ---: | ---: |
| Sampled average reward | 0.3690 | 0.8995 |
| Probability of a6 (index 5) | 11.11% | 99.85% |

These are sampled measurements. Training outcomes vary with the random seed and settings.

## Files

- `env.py`: the one-shot archer environment.
- `policy.py`: logits, numerically stable softmax, and action sampling.
- `archer.py`: sampled evaluation, manual REINFORCE gradients, and training.
