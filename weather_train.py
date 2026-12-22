"""Train a weather-dependent neural policy with episodic REINFORCE."""

import random

import torch

from weather_env import WeatherArcherEnv
from weather_policy import WeatherPolicy


def collect_episode(env, policy):
    """Return one complete trajectory with the policy held fixed throughout."""
    episode = {
        "states": [],
        "actions": [],
        "rewards": [],
        "log_probabilities": [],
    }

    state = env.reset()

    while True:
        # Save the weather used to choose this action, before the transition.
        episode["states"].append(state)
        action, log_probability = policy.sample_action(state)
        episode["actions"].append(action)
        # Retain the tensor's connection to the network for later training.
        episode["log_probabilities"].append(log_probability)

        next_state, reward, done = env.step(action)
        episode["rewards"].append(reward)
        state = next_state

        if done:
            break

    return episode


def returns_to_go(rewards):
    """Return current-plus-future reward totals, in original decision order.

    For example: [0.0, 0.9, 0.9] -> [1.8, 1.8, 0.9].
    Use undiscounted sums and leave the original rewards list unchanged.
    """
    returns = [0.0] * len(rewards)
    running_total = 0.0

    for index in reversed(range(len(rewards))):
        running_total += rewards[index]
        returns[index] = running_total
    return returns


class ReturnBaseline:
    """Mean past return for each (weather, decision position).

    Position matters because earlier decisions have more rewards left to earn.
    This is a table of observed averages, not another neural network.
    """

    def __init__(self):
        self.values = {}
        self.counts = {}

    def get(self, state, position):
        return self.values.get((state, position), 0.0)

    def update(self, states, returns):
        for position, (state, future_return) in enumerate(zip(states, returns)):
            key = (state, position)
            count = self.counts.get(key, 0) + 1
            previous = self.values.get(key, 0.0)
            self.values[key] = previous + (future_return - previous) / count
            self.counts[key] = count


def update_from_episode(episode, optimizer, baseline):
    """Make one network update using the completed episode and old baselines."""
    returns = returns_to_go(episode["rewards"])
    advantages = [
        future_return - baseline.get(state, position)
        for position, (state, future_return) in enumerate(zip(episode["states"], returns))
    ]
    log_probabilities = torch.stack(episode["log_probabilities"])
    # Returns and baselines are observed numbers, not quantities to differentiate.
    signals = log_probabilities.new_tensor(advantages)
    # PyTorch minimizes a loss, so negate the objective we want to increase.
    # Averaging over the fixed-length episode keeps the loss scale manageable.
    loss = -(log_probabilities * signals).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Only future episodes may use this episode's returns as their baseline.
    baseline.update(episode["states"], returns)
    return {
        "episode_reward": sum(episode["rewards"]),
        "loss": loss.item(),
    }


def train_policy(env, policy, num_episodes, learning_rate, report_every=100):
    """Collect a full episode, update once, then repeat with the new policy."""
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    baseline = ReturnBaseline()
    history = []
    window_reward = 0.0
    window_episodes = 0
    policy.train()

    for index in range(1, num_episodes + 1):
        episode = collect_episode(env, policy)
        stats = update_from_episode(episode, optimizer, baseline)
        history.append(stats)
        window_reward += stats["episode_reward"]
        window_episodes += 1
        if report_every and (index % report_every == 0 or index == num_episodes):
            average_return = window_reward / window_episodes
            print(
                f"Episode {index:>5,}: mean episode reward = {average_return:.3f}; "
                f"reward per decision = {average_return / env.max_steps:.4f}",
                flush=True,
            )
            window_reward = 0.0
            window_episodes = 0

    return history


@torch.no_grad()
def evaluate_policy(env, policy, num_episodes=200, seed=12345):
    """Measure sampled rewards without changing weights or training RNG streams."""
    python_rng = random.getstate()
    torch_rng = torch.random.get_rng_state()
    was_training = policy.training
    policy.eval()
    total_reward = 0.0
    decisions = 0
    try:
        random.seed(seed)
        torch.manual_seed(seed)
        for _ in range(num_episodes):
            episode = collect_episode(env, policy)
            total_reward += sum(episode["rewards"])
            decisions += len(episode["rewards"])
    finally:
        random.setstate(python_rng)
        torch.random.set_rng_state(torch_rng)
        policy.train(was_training)
    return {
        "mean_episode_reward": total_reward / num_episodes,
        "mean_reward_per_decision": total_reward / decisions,
    }


def main():
    seed = 42
    num_training_episodes = 2000
    learning_rate = 0.003
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = WeatherArcherEnv(max_steps=50)
    policy = WeatherPolicy()
    initial_probabilities = {state: policy.probabilities(state) for state in [env.WINDY, env.CLEAR]}

    before = evaluate_policy(env, policy)
    print(f"Before training: reward per decision = {before['mean_reward_per_decision']:.4f}")
    print(f"Training {num_training_episodes:,} episodes of {env.max_steps} decisions; learning rate = {learning_rate}")
    train_policy(env, policy, num_training_episodes, learning_rate)
    after = evaluate_policy(env, policy)
    print(f"After training: mean episode reward = {after['mean_episode_reward']:.3f}")
    print(f"After training: reward per decision = {after['mean_reward_per_decision']:.4f}")

    windy = policy.probabilities(env.WINDY)
    clear = policy.probabilities(env.CLEAR)
    print("\nAction   Windy before   Windy after   Clear before   Clear after")
    for action in range(10):
        name = "wait" if action == env.WAIT else f"a{action + 1}"
        print(
            f"{name:<6}  {initial_probabilities[env.WINDY][action]:>12.2%}  {windy[action]:>12.2%}  "
            f"{initial_probabilities[env.CLEAR][action]:>12.2%}  {clear[action]:>12.2%}"
        )


if __name__ == "__main__":
    main()
