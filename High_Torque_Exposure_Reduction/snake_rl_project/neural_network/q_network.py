# Q values for 9 gait actions

from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_size=237, action_count=9):
        super().__init__()
        self.action_count = action_count
        self.layers = nn.Sequential(
            nn.Linear(observation_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, observations):
        return self.layers(observations)
