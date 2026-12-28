# DQN: obs -> Q -> gait action

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from ...neural_network.preprocessing import ObservationPreprocessor
from ...neural_network.q_network import QNetwork

@dataclass(frozen=True)
class DQNConfig:
    # learning rate and discount factor
    learning_rate: float = 3e-4
    gamma: float = 0.99

    # buffer size and update intervals
    replay_capacity: int = 50_000
    batch_size: int = 64
    learning_starts: int = 1000
    train_frequency: int = 4
    target_update_interval: int = 250

    # epsilon decreases with training steps
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 15_000
    max_grad_norm: float = 10.0

class ReplayBuffer:
    # replay: obs, action, reward, next obs, termination
    def __init__(self, capacity, observation_size=237):
        self.capacity = capacity
        self.position = 0
        self.size = 0
        self.observations = torch.empty(capacity, observation_size)
        self.next_observations = torch.empty_like(self.observations)
        self.actions = torch.empty(capacity, dtype=torch.int64)
        self.rewards = torch.empty(capacity)
        self.terminated = torch.empty(capacity, dtype=torch.bool)

    def __len__(self):
        return self.size

    # replace oldest transition
    def add(self, observation, action, reward, next_observation, terminated):
        self.observations[self.position].copy_(observation.detach())
        self.next_observations[self.position].copy_(next_observation.detach())
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.terminated[self.position] = terminated
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    # sample from replay
    def sample(self, batch_size):
        idx = torch.randint(self.size, (batch_size,))
        return {name: getattr(self, name)[idx] for name in ("observations", "actions", "rewards", "next_observations", "terminated")}

# TD target = reward + gamma * next Q; true termination removes next Q
def compute_td_targets(rewards, q_next, terminated, gamma):
    return rewards + gamma * (~terminated).float() * q_next

class DQNAgent:
    def __init__(self, config=None, preprocessing=None):
        self.config = config or DQNConfig()
        self.preprocessing = preprocessing or ObservationPreprocessor()
        self.network = QNetwork()
        self.target_network = deepcopy(self.network).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        self.replay = ReplayBuffer(self.config.replay_capacity)
        self.updates = 0

    # epsilon schedule
    def epsilon(self, step):
        fraction = min(max(step, 0) / self.config.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    # epsilon-greedy action
    @torch.no_grad()
    def act(self, observation, epsilon=0.0):
        if epsilon > 0 and torch.rand(()).item() < epsilon:
            return int(torch.randint(self.network.action_count, ()).item())
        values = self.network(self.preprocessing(observation))
        return int(values.argmax(dim=-1).item())

    # scale obs before storing
    def remember(self, observation, action, reward, next_observation, terminated):
        self.replay.add(self.preprocessing(observation)[0], action, reward, self.preprocessing(next_observation)[0], terminated)

    def update(self):
        batch = self.replay.sample(self.config.batch_size)
        # Q for sampled actions
        q = self.network(batch["observations"]).gather(
            1, batch["actions"].unsqueeze(1)).squeeze(1)
        # next Q from target network
        with torch.no_grad():
            q_next = self.target_network(batch["next_observations"]).max(dim=1).values
            target = compute_td_targets(batch["rewards"], q_next, batch["terminated"], self.config.gamma)
        # Huber loss
        loss = F.smooth_l1_loss(q, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        # update target network
        if self.updates % self.config.target_update_interval == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        return dict(loss=loss.item(), mean_q=q.mean().item(), mean_target=target.mean().item(), grad_norm=float(grad), updates=self.updates)

    # save model and optimizer, not replay
    def save(self, path, task, steps, seed):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(algorithm="dqn", network=self.network.state_dict(),
                        target_network=self.target_network.state_dict(),
                        preprocessing=self.preprocessing.state_dict(),
                        optimizer=self.optimizer.state_dict(), config=asdict(self.config),
                        task_config=asdict(task), steps=steps, seed=seed,
                        updates=self.updates), tmp)
        tmp.replace(path)

    # load on CPU
    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("algorithm") != "dqn":
            raise ValueError("Expected a DQN checkpoint, not PPO")
        agent = cls(DQNConfig(**checkpoint["config"]))
        agent.network.load_state_dict(checkpoint["network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.preprocessing.load_state_dict(checkpoint["preprocessing"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.updates = checkpoint["updates"]
        return agent, checkpoint