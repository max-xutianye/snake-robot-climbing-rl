# define our actor-critic NN and output the action and value
import torch
from torch import nn
from torch.distributions import Categorical

# two layers of shared network (why 2 layers will be explained in the report), one layer for actor and one layer for critic
class ActorCritic(nn.Module):
    def __init__(self, observation_size=237, action_count=9):
        super().__init__()

        self.shared = nn.Sequential(nn.Linear(observation_size, 256),nn.ReLU(),nn.Linear(256, 128),nn.ReLU())
        self.actor = nn.Linear(128, action_count)
        self.critic = nn.Linear(128, 1)

    def forward(self, observations):
        features = self.shared(observations)
        logits = self.actor(features)
        values = self.critic(features).squeeze(-1)
        return logits, values

    # pick an action based on the policy
    @torch.no_grad()
    def act(self, observations, deterministic=False):
        logits, values = self(observations)
        distribution = Categorical(logits=logits)
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = distribution.sample()
        log_probs = distribution.log_prob(actions)
        return actions, log_probs, values

    # evaluate the log probability
    def evaluate_actions(self, observations, actions):
        logits, values = self(observations)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return log_probs, entropy, values