"""A small PyTorch policy for the two-state weather environment."""

import torch
from torch import nn
from torch.distributions import Categorical

from weather_env import WeatherArcherEnv


class WeatherPolicy(nn.Module):
    """Weather in, ten action logits out. Sampling also returns log-probability."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Linear(16, 10),
        )
        # Start with uniform action probabilities in both weather states.
        # The hidden layer keeps its random initialization so it can distinguish states.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state):
        """Encode the weather as two features, then return ten logits."""
        inputs = self.network[0].weight.new_tensor(self._features(state))
        return self.network(inputs)

    @staticmethod
    def _features(state):
        if type(state) is not int or state not in (WeatherArcherEnv.WINDY, WeatherArcherEnv.CLEAR):
            raise ValueError("State must be WINDY (0) or CLEAR (1).")
        return [1.0, 0.0] if state == WeatherArcherEnv.WINDY else [0.0, 1.0]

    def action_log_probabilities(self, states, actions):
        """Rescore recorded actions with CURRENT weights, without sampling."""
        if not states or len(states) != len(actions):
            raise ValueError("Provide equally sized, nonempty states and actions.")
        if any(type(action) is not int or not 0 <= action <= WeatherArcherEnv.WAIT for action in actions):
            raise ValueError("Actions must be integers from 0 through 9.")
        inputs = self.network[0].weight.new_tensor([self._features(state) for state in states])
        logits = self.network(inputs)
        action_indices = torch.tensor(actions, dtype=torch.long, device=logits.device)
        return Categorical(logits=logits).log_prob(action_indices)

    def action_distribution(self, state):
        """Let PyTorch convert the logits into a categorical distribution."""
        return Categorical(logits=self(state))

    def sample_action(self, state):
        """Return (action index, differentiable log-probability of that action)."""
        distribution = self.action_distribution(state)
        action = distribution.sample()
        # Keep this tensor connected to the network for later backpropagation.
        log_probability = distribution.log_prob(action)
        return action.item(), log_probability

    @torch.no_grad()
    def probabilities(self, state):
        """Return probabilities as a list for inspection, outside training."""
        return self.action_distribution(state).probs.tolist()


if __name__ == "__main__":
    torch.manual_seed(42)
    policy = WeatherPolicy()
    print("Untrained probabilities, ordered a1 through a9, then wait:")
    for state, name in [(WeatherArcherEnv.WINDY, "windy"), (WeatherArcherEnv.CLEAR, "clear")]:
        print(f"{name}: {[round(p, 4) for p in policy.probabilities(state)]}")
