import math
import random


INITIAL_LOGITS = [0.0] * 9


class SoftmaxPolicy:
    """One logit per action for our single-state environment.

    The policy uses its logits to calculate probabilities. It does not
    need access to the environment's rewards.
    """

    def __init__(self, logits):
        self.logits = list(logits)

    def probabilities(self):
        """Return a list of action probabilities in action-index order."""
        # Subtracting the maximum preserves probabilities and avoids overflow.
        max_logit = max(self.logits)
        exponentials = [math.exp(logit - max_logit) for logit in self.logits]
        denominator = sum(exponentials)
        return [value / denominator for value in exponentials]

    def sample_action(self):
        # TODO: Get the current action probabilities.
        # TODO: Create the action indices: 0 through 8.
        # TODO: Sample one index using those probabilities.
        # TODO: Return that index as an integer.
        probabilities = self.probabilities()
        chosen = random.choices([0,1,2,3,4,5,6,7,8], weights=probabilities, k=1)
        return chosen[0]
