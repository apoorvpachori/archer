import unittest
from unittest.mock import patch

from weather_env import WeatherArcherEnv


class WeatherArcherEnvTests(unittest.TestCase):
    def test_reset_restores_initial_state_and_counter(self):
        env = WeatherArcherEnv()
        env.step(env.WAIT)
        self.assertEqual(env.reset(), env.WINDY)
        self.assertEqual(env.steps, 0)

    def test_wait_clears_both_weather_states_without_randomness(self):
        for state in [WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR]:
            with self.subTest(state=state):
                env = WeatherArcherEnv()
                env.state = state
                with patch("weather_env.random.random") as draw:
                    self.assertEqual(env.step(env.WAIT), (env.CLEAR, 0.0, False))
                draw.assert_not_called()
                self.assertEqual(env.steps, 1)

    def test_all_windy_shots_miss_and_remain_windy(self):
        env = WeatherArcherEnv()
        with patch("weather_env.random.random") as draw:
            for action in range(9):
                with self.subTest(action=action):
                    self.assertEqual(env.step(action), (env.WINDY, 0.0, False))
        draw.assert_not_called()
        self.assertEqual(env.steps, 9)

    def test_clear_rewards_are_preserved_on_both_weather_transitions(self):
        rewards = [0.0, 0.1, 0.2, 0.4, 0.7, 0.9, 0.6, 0.3, 0.1]
        for action, reward in enumerate(rewards):
            # A nondefault probability also checks that configuration is respected.
            for draw, expected_state in [(0.2, WeatherArcherEnv.WINDY), (0.25, WeatherArcherEnv.CLEAR)]:
                with self.subTest(action=action, draw=draw):
                    env = WeatherArcherEnv()
                    env.state = env.CLEAR
                    env.wind_probability = 0.25
                    with patch("weather_env.random.random", return_value=draw):
                        self.assertEqual(env.step(action), (expected_state, reward, False))

    def test_final_shot_keeps_its_reward_and_requires_reset(self):
        env = WeatherArcherEnv(max_steps=2)
        self.assertEqual(env.step(env.WAIT), (env.CLEAR, 0.0, False))
        with patch("weather_env.random.random", return_value=0.05):
            self.assertEqual(env.step(5), (env.WINDY, 0.9, True))
        with self.assertRaises(RuntimeError):
            env.step(env.WAIT)
        self.assertEqual((env.state, env.steps), (env.WINDY, 2))
        self.assertEqual(env.reset(), env.WINDY)
        self.assertEqual(env.step(env.WAIT), (env.CLEAR, 0.0, False))

    def test_wait_also_ends_the_episode_at_the_limit(self):
        env = WeatherArcherEnv(max_steps=1)
        self.assertEqual(env.step(env.WAIT), (env.CLEAR, 0.0, True))
        self.assertEqual(env.steps, 1)

    def test_invalid_actions_do_not_change_state_or_consume_steps(self):
        env = WeatherArcherEnv()
        for action in [-1, 10, 0.5, 1.0, True, False, None, "5", [], {}]:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    env.step(action)
                self.assertEqual((env.state, env.steps), (env.WINDY, 0))

    def test_episode_length_must_be_a_positive_integer(self):
        for max_steps in [0, -1, True, 1.5, None, "50"]:
            with self.subTest(max_steps=max_steps):
                with self.assertRaises(ValueError):
                    WeatherArcherEnv(max_steps=max_steps)


if __name__ == "__main__":
    unittest.main()
