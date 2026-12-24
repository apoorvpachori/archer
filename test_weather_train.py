import math
import random
import unittest
from unittest.mock import patch

import torch

from weather_env import WeatherArcherEnv
from weather_policy import WeatherPolicy
from weather_train import (
    ReturnBaseline, collect_batch, collect_episode, evaluate_policy,
    prepare_ratio_batch, ratio_objective, returns_to_go, train_policy, update_from_batch,
    update_from_batch_with_ratio, update_from_episode,
)


class WeatherTrainingTests(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def make_two_decision_episode(self, policy, final_reward=0.9):
        states = [WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR]
        actions = [WeatherArcherEnv.WAIT, 5]
        return {
            "states": states,
            "actions": actions,
            "rewards": [0.0, final_reward],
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

    def test_batch_collection_keeps_policy_fixed_and_resets_each_episode(self):
        policy = WeatherPolicy()
        env = WeatherArcherEnv(max_steps=3)
        before = [parameter.detach().clone() for parameter in policy.parameters()]
        original_sample = policy.sample_action

        def checked_sample(state):
            self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, policy.parameters())))
            return original_sample(state)

        with patch.object(policy, "sample_action", side_effect=checked_sample) as sampler:
            episodes = collect_batch(env, policy, 3)
        self.assertEqual(sampler.call_count, 9)
        self.assertEqual(len(episodes), 3)
        for episode in episodes:
            self.assertEqual(episode["states"][0], env.WINDY)
            self.assertTrue(all(len(values) == 3 for values in episode.values()))
            self.assertTrue(all(logp.requires_grad for logp in episode["log_probabilities"]))

    def test_batch_update_uses_one_old_baseline_and_separate_episode_returns(self):
        policy = WeatherPolicy()
        episodes = [self.make_two_decision_episode(policy, reward) for reward in [0.9, 0.3]]
        baseline = ReturnBaseline()
        baseline.update(episodes[0]["states"], [0.2, 0.1])
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        original_step = optimizer.step

        def checked_step():
            self.assertAlmostEqual(baseline.get(WeatherArcherEnv.WINDY, 0), 0.2)
            self.assertAlmostEqual(baseline.get(WeatherArcherEnv.CLEAR, 1), 0.1)
            original_step()

        with patch.object(optimizer, "step", side_effect=checked_step) as step:
            stats = update_from_batch(episodes, optimizer, baseline)
        step.assert_called_once()
        # Returns remain [0.9, 0.9] and [0.3, 0.3], never crossing episodes.
        # With the shared old baseline, the four advantages average to 0.45.
        self.assertAlmostEqual(stats["loss"], -0.45 * math.log(0.1), places=5)
        self.assertEqual(stats["episode_rewards"], [0.9, 0.3])
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.WINDY, 0), (0.2 + 0.9 + 0.3) / 3)
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.CLEAR, 1), (0.1 + 0.9 + 0.3) / 3)

    def test_repeating_an_episode_does_not_multiply_the_gradient(self):
        single = WeatherPolicy()
        batched = WeatherPolicy()
        batched.load_state_dict(single.state_dict())
        for policy, count in [(single, 1), (batched, 4)]:
            episodes = [self.make_two_decision_episode(policy) for _ in range(count)]
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
            update_from_batch(episodes, optimizer, ReturnBaseline())
        for one, four in zip(single.parameters(), batched.parameters()):
            torch.testing.assert_close(one, four, atol=1e-7, rtol=1e-5)

    def test_training_counts_updates_and_keeps_a_final_partial_batch(self):
        for batch_size, epochs, expected_sizes, expected_updates in [
            (1, 1, [1, 1, 1, 1, 1], [1, 2, 3, 4, 5]),
            (2, 1, [2, 2, 1], [1, 1, 2, 2, 3]),
            (2, 3, [2, 2, 1], [3, 3, 6, 6, 9]),
        ]:
            with self.subTest(batch_size=batch_size, update_epochs=epochs):
                policy = WeatherPolicy()
                env = WeatherArcherEnv(max_steps=3)
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
                with patch("weather_train.torch.optim.Adam", return_value=optimizer), \
                     patch.object(optimizer, "step", wraps=optimizer.step) as step, \
                     patch("weather_train.collect_batch", wraps=collect_batch) as collect, \
                     patch.object(env, "reset", wraps=env.reset) as reset, \
                     patch.object(env, "step", wraps=env.step) as act:
                    history = train_policy(
                        env, policy, 5, 0.01,
                        report_every=0, batch_size=batch_size, update_epochs=epochs,
                    )
                self.assertEqual(step.call_count, len(expected_sizes) * epochs)
                self.assertEqual([call.args[2] for call in collect.call_args_list], expected_sizes)
                self.assertEqual(reset.call_count, 5)
                self.assertEqual(act.call_count, 15)
                self.assertEqual(len(history), 5)
                self.assertEqual([record["update"] for record in history], expected_updates)

    def test_invalid_or_empty_batches_are_rejected(self):
        for batch_size in [0, -1, True, 1.5]:
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(ValueError):
                    collect_batch(None, None, batch_size)
                with self.assertRaises(ValueError):
                    train_policy(None, None, 5, 0.01, batch_size=batch_size)
        with self.assertRaises(ValueError):
            update_from_batch([], None, ReturnBaseline())
        with self.assertRaises(ValueError):
            prepare_ratio_batch([], ReturnBaseline())
        for epochs in [0, -1, True, 1.5]:
            with self.subTest(update_epochs=epochs):
                with self.assertRaises(ValueError):
                    train_policy(None, None, 5, 0.01, update_epochs=epochs)
                with self.assertRaises(ValueError):
                    update_from_batch_with_ratio(None, [], None, ReturnBaseline(), epochs)

    def test_recorded_actions_are_rescored_without_sampling(self):
        policy = WeatherPolicy()
        with torch.no_grad():
            policy.network[-1].bias.copy_(torch.linspace(-0.4, 0.5, 10))
        states = [WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR, WeatherArcherEnv.WINDY]
        actions = [9, 5, 0]
        with patch.object(policy, "sample_action", side_effect=AssertionError("Must not sample")):
            batched = policy.action_log_probabilities(states, actions)
        individual = torch.stack([
            policy.action_distribution(state).log_prob(torch.tensor(action))
            for state, action in zip(states, actions)
        ])
        torch.testing.assert_close(batched, individual)
        self.assertTrue(batched.requires_grad)

    def test_ratio_preparation_freezes_old_probabilities_and_advantages(self):
        policy = WeatherPolicy()
        episode = self.make_two_decision_episode(policy)
        baseline = ReturnBaseline()
        baseline.update(episode["states"], [0.4, 0.8])
        data = prepare_ratio_batch([episode], baseline)[0]
        self.assertFalse(data["old_log_probabilities"].requires_grad)
        self.assertIsNone(data["old_log_probabilities"].grad_fn)
        self.assertFalse(data["advantages"].requires_grad)
        torch.testing.assert_close(data["advantages"], torch.tensor([0.5, 0.1]))
        original_logps = data["old_log_probabilities"].clone()
        baseline.update(episode["states"], [100.0, 100.0])
        with torch.no_grad():
            policy.network[-1].bias[9] += 1.0
        torch.testing.assert_close(data["old_log_probabilities"], original_logps)
        torch.testing.assert_close(data["advantages"], torch.tensor([0.5, 0.1]))

    def test_first_ratio_gradient_matches_reinforce(self):
        reference = WeatherPolicy()
        with torch.no_grad():
            reference.network[-1].bias.copy_(torch.linspace(-0.4, 0.5, 10))
        reused = WeatherPolicy()
        reused.load_state_dict(reference.state_dict())
        for policy, ratio_version in [(reference, False), (reused, True)]:
            episode = self.make_two_decision_episode(policy)
            baseline = ReturnBaseline()
            baseline.update(episode["states"], [1.1, 0.2])
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
            if ratio_version:
                stats = update_from_batch_with_ratio(policy, [episode], optimizer, baseline, update_epochs=1)
                self.assertAlmostEqual(stats["ratio_ranges"][0][0], 1.0, places=6)
                self.assertAlmostEqual(stats["ratio_ranges"][0][1], 1.0, places=6)
            else:
                update_from_batch([episode], optimizer, baseline)
        for raw, ratio in zip(reference.parameters(), reused.parameters()):
            torch.testing.assert_close(raw, ratio, atol=1e-7, rtol=1e-5)

    def test_reuse_keeps_old_data_fixed_and_updates_baseline_only_once(self):
        policy = WeatherPolicy()
        episodes = [self.make_two_decision_episode(policy, reward) for reward in [0.9, 0.3]]
        old_logps = [logp for episode in episodes for logp in episode["log_probabilities"]]
        for logp in old_logps:
            logp.retain_grad()
        old_values = [logp.detach().clone() for logp in old_logps]
        baseline = ReturnBaseline()
        baseline.update(episodes[0]["states"], [0.2, 0.1])
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)
        original_step = optimizer.step

        def checked_step():
            self.assertAlmostEqual(baseline.values[(WeatherArcherEnv.WINDY, 0)], 0.2)
            self.assertAlmostEqual(baseline.values[(WeatherArcherEnv.CLEAR, 1)], 0.1)
            original_step()

        with patch.object(optimizer, "step", side_effect=checked_step) as step, \
             patch.object(baseline, "get", wraps=baseline.get) as reads:
            stats = update_from_batch_with_ratio(policy, episodes, optimizer, baseline, update_epochs=3)
        self.assertEqual(step.call_count, 3)
        self.assertEqual(reads.call_count, 4)
        self.assertEqual(len(stats["epoch_losses"]), 3)
        self.assertEqual(stats["episode_rewards"], [0.9, 0.3])
        self.assertAlmostEqual(stats["ratio_ranges"][0][0], 1.0, places=6)
        self.assertAlmostEqual(stats["ratio_ranges"][0][1], 1.0, places=6)
        self.assertGreater(stats["ratio_ranges"][1][1], 1.0)
        self.assertEqual(baseline.counts[(WeatherArcherEnv.WINDY, 0)], 3)
        self.assertEqual(baseline.counts[(WeatherArcherEnv.CLEAR, 1)], 3)
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.WINDY, 0), (0.2 + 0.9 + 0.3) / 3)
        self.assertAlmostEqual(baseline.get(WeatherArcherEnv.CLEAR, 1), (0.1 + 0.9 + 0.3) / 3)
        for logp, old in zip(old_logps, old_values):
            self.assertIsNone(logp.grad)
            torch.testing.assert_close(logp.detach(), old)
        final_ratios = [
            math.exp(policy.action_distribution(state).log_prob(torch.tensor(action)).item() - old.item())
            for episode in episodes
            for state, action, old in zip(episode["states"], episode["actions"], episode["log_probabilities"])
        ]
        self.assertAlmostEqual(stats["ratio_min"], min(final_ratios), places=6)
        self.assertAlmostEqual(stats["ratio_max"], max(final_ratios), places=6)

    def test_nonfinite_ratio_loss_stops_before_updating(self):
        for clip_epsilon in [None, 0.2]:
            with self.subTest(clip_epsilon=clip_epsilon):
                policy = WeatherPolicy()
                episode = self.make_two_decision_episode(policy)
                episode["log_probabilities"] = [torch.tensor(-1000.0), torch.tensor(-1000.0)]
                baseline = ReturnBaseline()
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
                with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                    with self.assertRaises(FloatingPointError):
                        update_from_batch_with_ratio(
                            policy, [episode], optimizer, baseline, clip_epsilon=clip_epsilon,
                        )
                step.assert_not_called()
                self.assertEqual(baseline.counts, {})

    def test_clipped_scores_and_gradients_for_both_advantage_signs(self):
        for advantage, expected_scores, expected_gradients in [
            (0.5, [0.3, 0.45, 0.55, 0.6], [0.5, 0.5, 0.5, 0.0]),
            (-0.5, [-0.4, -0.45, -0.55, -0.7], [0.0, -0.5, -0.5, -0.5]),
        ]:
            with self.subTest(advantage=advantage):
                ratios = torch.tensor([0.6, 0.9, 1.1, 1.4], requires_grad=True)
                original = ratios.detach().clone()
                advantages = torch.full_like(ratios, advantage)
                scores = ratio_objective(ratios, advantages, clip_epsilon=0.2)
                gradients, = torch.autograd.grad(scores.sum(), ratios)
                torch.testing.assert_close(scores, torch.tensor(expected_scores))
                torch.testing.assert_close(gradients, torch.tensor(expected_gradients))
                # Clipping must not mutate or directly bound the actual ratios.
                torch.testing.assert_close(ratios.detach(), original)

    def test_clipping_can_be_disabled_and_zero_advantage_has_zero_gradient(self):
        ratios = torch.tensor([0.6, 1.4], requires_grad=True)
        advantages = torch.tensor([-0.5, 0.5])
        torch.testing.assert_close(ratio_objective(ratios, advantages), torch.tensor([-0.3, 0.7]))
        for epsilon in [None, 0.1, 0.2]:
            scores = ratio_objective(ratios, torch.zeros_like(ratios), epsilon)
            gradients, = torch.autograd.grad(scores.sum(), ratios)
            torch.testing.assert_close(scores, torch.zeros_like(ratios))
            torch.testing.assert_close(gradients, torch.zeros_like(ratios))
        custom = ratio_objective(torch.tensor([0.6, 1.4]), advantages, clip_epsilon=0.1)
        torch.testing.assert_close(custom, torch.tensor([-0.45, 0.55]))

    def test_clipping_removes_incentive_without_forcing_probability_back_inside(self):
        for epsilon in [None, 0.2]:
            with self.subTest(clip_epsilon=epsilon):
                policy = WeatherPolicy()
                state, action = WeatherArcherEnv.CLEAR, 5
                old_logp = policy.action_distribution(state).log_prob(torch.tensor(action))
                episode = {
                    "states": [state], "actions": [action], "rewards": [0.9],
                    "log_probabilities": [old_logp],
                }
                # Move from old probability 0.1 to current probability 0.2.
                with torch.no_grad():
                    policy.network[-1].bias[action] = math.log(2.25)
                before = [parameter.detach().clone() for parameter in policy.parameters()]
                probability_before = policy.probabilities(state)[action]
                baseline = ReturnBaseline()
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)
                stats = update_from_batch_with_ratio(
                    policy, [episode], optimizer, baseline, update_epochs=1, clip_epsilon=epsilon,
                )
                if epsilon is None:
                    self.assertGreater(policy.probabilities(state)[action], probability_before)
                else:
                    self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, policy.parameters())))
                    self.assertGreater(stats["ratio_min"], 1.2)
                    self.assertAlmostEqual(stats["ratio_min"], 2.0, places=5)
                    self.assertEqual(stats["ratio_outside_fraction"], 1.0)
                self.assertEqual(baseline.counts[(state, 0)], 1)

    def test_first_clipped_update_matches_unclipped_update(self):
        reference = WeatherPolicy()
        clipped = WeatherPolicy()
        clipped.load_state_dict(reference.state_dict())
        for policy, epsilon in [(reference, None), (clipped, 0.2)]:
            episode = self.make_two_decision_episode(policy)
            baseline = ReturnBaseline()
            baseline.update(episode["states"], [1.1, 0.2])
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
            update_from_batch_with_ratio(
                policy, [episode], optimizer, baseline, update_epochs=1, clip_epsilon=epsilon,
            )
        for ordinary, bounded in zip(reference.parameters(), clipped.parameters()):
            torch.testing.assert_close(ordinary, bounded, atol=1e-7, rtol=1e-5)

    def test_invalid_clip_settings_are_rejected(self):
        for epsilon in [0, -0.1, 1, 2, True, "0.2", float("nan"), float("inf")]:
            with self.subTest(clip_epsilon=epsilon):
                with self.assertRaises(ValueError):
                    ratio_objective(torch.ones(1), torch.ones(1), epsilon)
                with self.assertRaises(ValueError):
                    train_policy(None, None, 5, 0.01, clip_epsilon=epsilon)
                with self.assertRaises(ValueError):
                    update_from_batch_with_ratio(None, [], None, ReturnBaseline(), clip_epsilon=epsilon)


if __name__ == "__main__":
    unittest.main()
