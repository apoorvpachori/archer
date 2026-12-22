import random


class WeatherArcherEnv:
    """Two weather states, nine shooting angles, and a wait action.

    States: WINDY (0), CLEAR (1).
    Actions: shooting indices 0 through 8, WAIT (9).

    Episode convention: start windy and stop after max_steps decisions.
    Waiting counts as a decision. A weather change after a clear-weather
    shot affects the NEXT decision, not the reward for the current shot.
    """

    WINDY = 0
    CLEAR = 1
    WAIT = 9

    def __init__(self, max_steps=50):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")

        # Shooting rewards occupy indices 0 through 8; wait has reward 0 at index 9.
        self.clear_rewards = [0.0, 0.1, 0.2, 0.4, 0.7, 0.9, 0.6, 0.3, 0.1, 0.0]
        self.windy_reward = 0
        self.wind_probability = 0.1
        self.max_steps = max_steps
        self.state = self.WINDY
        self.steps = 0

    def reset(self):
        self.steps = 0
        self.state = self.WINDY
        return self.state

    def step(self, action):
        """Take one decision; require reset() after the final decision."""
        if self.steps >= self.max_steps:
            raise RuntimeError("Episode has ended. Call reset() before stepping again.")
        if type(action) is not int or not 0 <= action <= self.WAIT:
            raise ValueError("Action must be an integer from 0 through 9.")

        if action == self.WAIT:
            reward = self.clear_rewards[self.WAIT]
            self.state = self.CLEAR
        elif self.state == self.WINDY:
            reward = self.windy_reward
        else:
            # Score this shot using the current clear weather, then transition.
            reward = self.clear_rewards[action]
            if random.random() < self.wind_probability:
                self.state = self.WINDY

        self.steps += 1
        done = self.steps >= self.max_steps
        return self.state, reward, done
