"""A2C policy with tanh-squashed actions, so residuals stay in [-1, 1].

We use SB3's SquashedDiagGaussianDistribution so the log-probs match the
actions actually sent, instead of clipping a plain Gaussian.
"""
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class LocalResidualPolicy(ActorCriticPolicy):
    """Normal SB3 actor-critic MLP, but with the tanh Gaussian distribution."""

    def _build(self, lr_schedule):
        # swap in the squashed distribution before the parent builds the action head.
        # it subclasses DiagGaussianDistribution, so the rest of SB3 still works
        self.action_dist = SquashedDiagGaussianDistribution(self.action_space.shape[0])
        self._squash_output = True
        super()._build(lr_schedule)
