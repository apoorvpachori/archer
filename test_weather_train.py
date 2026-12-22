import math
import random
import unittest
from unittest.mock import patch

import torch

from weather_env import WeatherArcherEnv
from weather_policy import WeatherPolicy
from weather_train import ReturnBaseline, collect_episode, evaluate_policy, returns_to_go, update_from_episode


class WeatherTrainingTests(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def make_two_decision_episode(self, policy):
        states = [WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR]
        actions = [WeatherArcherEnv.WAIT, 5]
        return {
            "states": states,
            "actions": actions,
            "rewards": [0.0, 0.9],
            "log_probabilities": [
                policy.action_distribution(state).log_prob(torch.tensor(action))
                for state, action in zip(states, actions)
            ],
        }

    def test_returns_include_current_and_later_rewards(self):
        for rewards, expected in [
            ([], []), ([0.9], [0.9]), ([0.0, 0.9, 0.9], [1.8, 1.8, 0.9]),
            ([1.0, -2.0, 3.0], [2.0, 1.0, 3.0]),
        ]:
            with self.subTest(rewards=rewards):
                original = rewards.copy()
                actual = returns_to_go(rewards)
                self.assertEqual(len(actual), len(expected))
                for result, target in zip(actual, expected):
                    self.assertAlmostEqual(result, target)
                self.assertEqual(rewards, original)

    def test_collector_preserves_network_and_differentiable_records(self):
        policy = WeatherPolicy()
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        episode = collect_episode(WeatherArcherEnv(max_steps=50), policy)
        self.assertTrue(all(len(values) == 50 for values in episode.values()))
        self.assertEqual(episode["states"][0], WeatherArcherEnv.WINDY)
        self.assertTrue(all(logp.requires_grad for logp in episode["log_probabilities"]))
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, policy.parameters())))

    def test_baseline_separates_weather_and_position_and_averages_past_returns(self):
        baseline = ReturnBaseline()
        windy, clear = WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR
        self.assertEqual(baseline.get(windy, 0), 0.0)
        baseline.update([windy, clear], [3.0, 2.0])
        baseline.update([windy, clear], [5.0, 4.0])
        self.assertEqual(baseline.get(windy, 0), 4.0)
        self.assertEqual(baseline.get(clear, 1), 3.0)
        self.assertEqual(baseline.get(clear, 0), 0.0)
        self.assertEqual(baseline.get(windy, 1), 0.0)

    def test_update_credits_waiting_uses_old_baseline_and_reports_raw_reward(self):
        policy = WeatherPolicy()
        episode = self.make_two_decision_episode(policy)
        baseline = ReturnBaseline()
        baseline.update(episode["states"], [0.4, 0.8])
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        original_step = optimizer.step
        events = []

        def checked_step():
            self.assertAlmostEqual(baseline.get(WeatherArcherEnv.WINDY, 0), 0.4)
            self.assertAlmostEqual(baseline.get(WeatherArcherEnv.CLEAR, 1), 0.8)
            events.append("step")
            original_step()

        with patch.object(optimizer, "step", side_effect=checked_step):
            stats = update_from_episode(episode, optimizer, baseline)

        self.assertEqual(events, ["step"])
        # Future returns are [0.9, 0.9], so advantages are [0.5, 0.1].
        self.assertAlmostEqual(stats["loss"], -0.3 * math.log(0.1), places=5)
        self.assertAlmostEqual(stats["episode_reward"], 0.9)
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.WINDY, 0), 0.65)
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.CLEAR, 1), 0.85)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, policy.parameters())))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in policy.parameters()))

    def test_zero_advantage_produces_no_sgd_update(self):
        policy = WeatherPolicy()
        episode = self.make_two_decision_episode(policy)
        baseline = ReturnBaseline()
        baseline.update(episode["states"], [0.9, 0.9])
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        stats = update_from_episode(episode, optimizer, baseline)
        self.assertEqual(stats["loss"], 0.0)
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, policy.parameters())))

    def test_evaluation_preserves_weights_mode_and_training_random_streams(self):
        policy = WeatherPolicy()
        policy.eval()
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        python_rng = random.getstate()
        torch_rng = torch.random.get_rng_state().clone()
        result = evaluate_policy(WeatherArcherEnv(max_steps=3), policy, num_episodes=2)
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
        self.assertFalse(policy.training)
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, policy.parameters())))
        self.assertAlmostEqual(result["mean_reward_per_decision"], result["mean_episode_reward"] / 3)


if __name__ == "__main__":
    unittest.main()
