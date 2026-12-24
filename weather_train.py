"""Train with batched REINFORCE, unclipped ratio updates, or PPO-Clip."""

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


def collect_batch(env, policy, batch_size):
    """Collect complete episodes with the same unchanged policy weights."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    return [collect_episode(env, policy) for _ in range(batch_size)]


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


def update_from_batch(episodes, optimizer, baseline):
    """Average episode losses, update once, then update the historical baseline."""
    if not episodes:
        raise ValueError("A batch must contain at least one episode.")

    episode_losses = []
    batch_returns = []
    for episode in episodes:
        # Calculate separately so credit never crosses an episode boundary.
        returns = returns_to_go(episode["rewards"])
        batch_returns.append(returns)
        advantages = [
            future_return - baseline.get(state, position)
            for position, (state, future_return) in enumerate(zip(episode["states"], returns))
        ]
        log_probabilities = torch.stack(episode["log_probabilities"])
        # Returns and baselines are fixed feedback, not differentiated.
        signals = log_probabilities.new_tensor(advantages)
        # PyTorch minimizes a loss, so negate the objective we want to increase.
        episode_losses.append(-(log_probabilities * signals).mean())

    # The mean averages gradients across episodes instead of multiplying their scale.
    loss = torch.stack(episode_losses).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Every advantage above used the SAME baseline from earlier batches.
    # Only future batches may use these episodes' observed returns.
    for episode, returns in zip(episodes, batch_returns):
        baseline.update(episode["states"], returns)
    return {
        "episode_rewards": [sum(episode["rewards"]) for episode in episodes],
        "loss": loss.item(),
    }


def update_from_episode(episode, optimizer, baseline):
    """Keep the original single-episode update available as a batch of size one."""
    stats = update_from_batch([episode], optimizer, baseline)
    return {"episode_reward": stats["episode_rewards"][0], "loss": stats["loss"]}


def prepare_ratio_batch(episodes, baseline):
    """Freeze old probabilities and advantages before any updates to this batch."""
    if not episodes:
        raise ValueError("A batch must contain at least one episode.")
    prepared = []
    for episode in episodes:
        length = len(episode["rewards"])
        if not length or any(len(episode[key]) != length for key in ["states", "actions", "log_probabilities"]):
            raise ValueError("Each episode must have equally sized, nonempty records.")
        returns = returns_to_go(episode["rewards"])
        # This is a reference to the collection policy, never a training graph.
        old_log_probabilities = torch.stack(episode["log_probabilities"]).detach().clone()
        advantages = old_log_probabilities.new_tensor([
            future_return - baseline.get(state, position)
            for position, (state, future_return) in enumerate(zip(episode["states"], returns))
        ])
        prepared.append({
            "states": list(episode["states"]),
            "actions": list(episode["actions"]),
            "old_log_probabilities": old_log_probabilities,
            "advantages": advantages,
            "returns": returns,
        })
    return prepared


def _validate_clip_epsilon(clip_epsilon):
    if clip_epsilon is not None and (
        type(clip_epsilon) not in (int, float) or not 0 < clip_epsilon < 1
    ):
        raise ValueError("clip_epsilon must be between 0 and 1, or None to disable clipping.")


def ratio_objective(ratios, advantages, clip_epsilon=None):
    """Return each decision's maximization score, with optional PPO clipping."""
    _validate_clip_epsilon(clip_epsilon)
    ordinary = ratios * advantages
    if clip_epsilon is None:
        return ordinary

    clipped_ratios = ratios.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    clipped = clipped_ratios * advantages
    # Choose the LOWER score, not just the clamped ratio. This preserves
    # penalties when probabilities move in the wrong direction for the advantage.
    return torch.minimum(ordinary, clipped)


def update_from_batch_with_ratio(policy, episodes, optimizer, baseline, update_epochs=4, clip_epsilon=None):
    """Reuse fixed experiences, optionally using the PPO-Clip objective."""
    if type(update_epochs) is not int or update_epochs < 1:
        raise ValueError("update_epochs must be a positive integer.")
    _validate_clip_epsilon(clip_epsilon)
    prepared = prepare_ratio_batch(episodes, baseline)
    losses = []
    ratio_ranges = []

    for _ in range(update_epochs):
        episode_losses = []
        epoch_ratios = []
        for data in prepared:
            # A new forward pass and graph on every epoch; no action is resampled.
            new_log_probabilities = policy.action_log_probabilities(data["states"], data["actions"])
            # exp(log(new_probability) - log(old_probability)) = new / old.
            ratios = torch.exp(new_log_probabilities - data["old_log_probabilities"])
            if not torch.isfinite(ratios).all():
                raise FloatingPointError("A probability ratio became non-finite.")
            scores = ratio_objective(ratios, data["advantages"], clip_epsilon)
            episode_losses.append(-scores.mean())
            epoch_ratios.append(ratios.detach())

        loss = torch.stack(episode_losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("The probability-ratio loss became non-finite.")
        all_ratios = torch.cat(epoch_ratios)
        ratio_ranges.append((all_ratios.min().item(), all_ratios.max().item()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Measure the final drift relative to the ORIGINAL collection probabilities.
    with torch.no_grad():
        final_ratios = torch.cat([
            torch.exp(policy.action_log_probabilities(data["states"], data["actions"]) - data["old_log_probabilities"])
            for data in prepared
        ])

    # Count each observed return once, after ALL updates, not once per epoch.
    for data in prepared:
        baseline.update(data["states"], data["returns"])
    stats = {
        "episode_rewards": [sum(episode["rewards"]) for episode in episodes],
        "loss": losses[-1],
        "epoch_losses": losses,
        "ratio_ranges": ratio_ranges,
        "ratio_min": final_ratios.min().item(),
        "ratio_max": final_ratios.max().item(),
    }
    if clip_epsilon is not None:
        outside = (final_ratios < 1 - clip_epsilon) | (final_ratios > 1 + clip_epsilon)
        # Diagnostic only: clipping does NOT force the actual ratios into this range.
        stats["ratio_outside_fraction"] = outside.float().mean().item()
    return stats


def train_policy(env, policy, num_episodes, learning_rate, report_every=100, batch_size=16, update_epochs=4, clip_epsilon=0.2):
    """Use update_epochs=1 for the original single-update batched REINFORCE.

    History still has one record per episode. Records from the same batch
    share the final loss and cumulative optimizer-update count. A final
    partial batch is also trained. Larger update_epochs enables ratio reuse.
    Set clip_epsilon=None for unclipped reuse; otherwise use PPO-Clip.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if type(update_epochs) is not int or update_epochs < 1:
        raise ValueError("update_epochs must be a positive integer.")
    _validate_clip_epsilon(clip_epsilon)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    baseline = ReturnBaseline()
    history = []
    window_reward = 0.0
    window_episodes = 0
    optimizer_updates = 0
    policy.train()

    for batch_number, start in enumerate(range(0, num_episodes, batch_size), start=1):
        count = min(batch_size, num_episodes - start)
        if update_epochs == 1:
            episodes = collect_batch(env, policy, count)
            stats = update_from_batch(episodes, optimizer, baseline)
        else:
            # Old log-probabilities are data; only the rescoring pass needs gradients.
            with torch.no_grad():
                episodes = collect_batch(env, policy, count)
            stats = update_from_batch_with_ratio(
                policy, episodes, optimizer, baseline,
                update_epochs=update_epochs, clip_epsilon=clip_epsilon,
            )
        optimizer_updates += update_epochs
        for episode_reward in stats["episode_rewards"]:
            record = {
                "episode_reward": episode_reward, "loss": stats["loss"],
                "batch": batch_number, "update": optimizer_updates,
            }
            if "ratio_min" in stats:
                record.update(ratio_min=stats["ratio_min"], ratio_max=stats["ratio_max"])
            if "ratio_outside_fraction" in stats:
                record["ratio_outside_fraction"] = stats["ratio_outside_fraction"]
            history.append(record)
            window_reward += episode_reward
            window_episodes += 1
        completed = start + count
        if report_every and (window_episodes >= report_every or completed == num_episodes):
            average_return = window_reward / window_episodes
            progress = (
                f"Episodes {completed:>5,}/{num_episodes:,} | batch {batch_number:>3,} | "
                f"updates {optimizer_updates:>4,}: "
                f"mean episode reward = {average_return:.3f}; "
                f"reward per decision = {average_return / env.max_steps:.4f}"
            )
            if "ratio_min" in stats:
                progress += f"; last batch ratio range = [{stats['ratio_min']:.2f}, {stats['ratio_max']:.2f}]"
            if "ratio_outside_fraction" in stats:
                progress += f"; outside clip range = {stats['ratio_outside_fraction']:.1%}"
            print(progress, flush=True)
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
    batch_size = 16
    update_epochs = 4
    clip_epsilon = 0.2  # Set to None to compare with unclipped ratio training.
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = WeatherArcherEnv(max_steps=50)
    policy = WeatherPolicy()
    initial_probabilities = {state: policy.probabilities(state) for state in [env.WINDY, env.CLEAR]}

    before = evaluate_policy(env, policy)
    print(f"Before training: reward per decision = {before['mean_reward_per_decision']:.4f}")
    num_batches = (num_training_episodes + batch_size - 1) // batch_size
    print(
        f"Training {num_training_episodes:,} episodes of {env.max_steps} decisions; "
        f"batch size = {batch_size} episodes; epochs per batch = {update_epochs}; "
        f"optimizer updates = {num_batches * update_epochs}; "
        f"learning rate = {learning_rate}; clip epsilon = {clip_epsilon}"
    )
    train_policy(
        env, policy, num_training_episodes, learning_rate,
        batch_size=batch_size, update_epochs=update_epochs, clip_epsilon=clip_epsilon,
    )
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
