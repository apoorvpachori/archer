class ArcherEnv:
    """A one-state environment where each shot ends the episode."""

    def __init__(self):
        # TODO: Define the nine actions (Python indices 0 through 8).
        # TODO: Define the corresponding deterministic rewards.
        self.rewards = [0, 0.1, 0.2, 0.4, 0.7, 0.9, 0.6, 0.3, 0.1]

    def reset(self):
        # TODO: Return an identifier for the single initial state.
        return 0

    def step(self, action):
        # TODO: Validate the action before using it as an index.
        # TODO: Retrieve the reward for the chosen action.
        # TODO: Return (next_state, reward, done).
        # Remember: every shot completes an episode.
        if type(action) is int and action >= 0 and action < len(self.rewards):
            return 0, self.rewards[action], True
        else:
            raise ValueError
