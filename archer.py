import random

from env import ArcherEnv
from policy import INITIAL_LOGITS, SoftmaxPolicy


def evaluate_policy(env, policy, num_episodes):
    """Estimate the policy's average reward from sampled shots.

    Each shot is one complete episode. Keep the policy's logits fixed
    during evaluation and use only rewards returned by env.step().
    """
    total = 0
    for _ in range(num_episodes):
        env.reset()
        action = policy.sample_action()
        next_state, reward, done = env.step(action)
        total += reward
    return total / num_episodes


def sampled_gradients(probabilities, action, reward):
    """Estimate the logit gradient from one sampled action and its reward.

    probabilities must be the distribution that generated action.
    Return one entry per logit, without changing the policy.
    No reward table or exact expected reward is needed.
    """
    # REINFORCE estimate for logit i:
    #   observed_reward * (indicator(i == sampled_action) - probability_i)
    # The indicator is 1 for the sampled action and 0 for every other action.

    gradients = []
    for index, probability in enumerate(probabilities):
        indicator = 1 if index == action else 0
        gradient = reward * (indicator - probability)
        gradients.append(gradient)
    return gradients


def train_policy(env, policy, num_episodes, learning_rate, report_every=0):
    """Update the policy after every shot and return the observed rewards.

    Learning uses only sampled actions and rewards returned by env.step().
    Set report_every to a positive interval to print training progress.
    """
    rewards = []
    window_reward = 0.0
    window_count = 0

    for episode in range(1, num_episodes + 1):
        env.reset()
        # Record the distribution that generates this shot before any update.
        probabilities = policy.probabilities()
        action = policy.sample_action()
        next_state, reward, done = env.step(action)

        gradients = sampled_gradients(probabilities, action, reward)
        for index, gradient in enumerate(gradients):
            # Gradient ascent: move toward higher expected reward.
            policy.logits[index] += learning_rate * gradient

        rewards.append(reward)
        window_reward += reward
        window_count += 1
        if report_every and (episode % report_every == 0 or episode == num_episodes):
            average_reward = window_reward / window_count
            print(
                f"Shot {episode:>6,}: average reward over the last "
                f"{window_count:,} shots = {average_reward:.4f}"
            )
            window_reward = 0.0
            window_count = 0

    return rewards


def main():
    seed = 42
    num_training_episodes = 10_000
    num_evaluation_episodes = 10_000
    learning_rate = 0.1
    random.seed(seed)

    env = ArcherEnv()
    policy = SoftmaxPolicy(INITIAL_LOGITS)
    initial_probabilities = policy.probabilities()
    initial_logits = policy.logits.copy()

    before_reward = evaluate_policy(env, policy, num_evaluation_episodes)
    print(f"Sampled average reward before training: {before_reward:.4f}")
    print(f"Training for {num_training_episodes:,} shots; learning rate = {learning_rate}; seed = {seed}")
    train_policy(env, policy, num_training_episodes, learning_rate, report_every=1_000)
    after_reward = evaluate_policy(env, policy, num_evaluation_episodes)
    print(f"Sampled average reward after training:  {after_reward:.4f}")

    print("\nAction  Initial probability  Final probability  Initial logit  Final logit")
    for index, probability in enumerate(policy.probabilities()):
        print(
            f"a{index + 1:<5}  {initial_probabilities[index]:>18.2%}  "
            f"{probability:>17.2%}  {initial_logits[index]:>13.4f}  "
            f"{policy.logits[index]:>11.4f}"
        )


if __name__ == "__main__":
    main()
