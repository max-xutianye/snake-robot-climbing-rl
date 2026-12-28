# PPO: collect rollout, update actor and critic
# PPO algorithm reference, not a source-code repository (only logics): https://arxiv.org/abs/1707.06347

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ...neural_network import ActorCritic, ObservationPreprocessor

@dataclass(frozen=True)
class PPOConfig:
    # rollout length and optimization settings
    learning_rate: float = 3e-4
    rollout_steps: int = 2048
    minibatch_size: int = 64
    epochs: int = 10

    # discount factor and GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # policy clipping and loss weights
    clip_ratio: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03

def compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    # timeout: use next V; termination: next V = 0
    # stop GAE at either episode ending
    adv = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype)
    # GAE backwards
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]).float() - values[t]
        gae = delta + gamma * lam * (~(terminated[t] | truncated[t])).float() * gae
        adv[t] = gae
    return adv, adv + values

class PPOAgent:
    def __init__(self, config=None, preprocessing=None):
        self.config = config or PPOConfig()
        self.network = ActorCritic()
        self.preprocessing = preprocessing or ObservationPreprocessor()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)

    def update(self, batch):
        c = self.config
        adv, ret = compute_gae(
            batch["rewards"], batch["values"], batch["next_values"],
            batch["terminated"], batch["truncated"], c.gamma, c.gae_lambda)
        # normalize advantage
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        stats = []
        stop = False
        # shuffle rollout each epoch
        for _ in range(c.epochs):
            order = torch.randperm(len(adv))
            for idx in order.split(c.minibatch_size):
                logp, entropy, values = self.network.evaluate_actions(batch["observations"][idx], batch["actions"][idx])
                # probability ratio
                log_ratio = logp - batch["log_probs"][idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean()
                if not torch.isfinite(kl):
                    raise RuntimeError("Non-finite PPO probability ratio")
                # stop when KL is too large
                if kl > 1.5 * c.target_kl:
                    stop = True
                    break
                # clipped actor loss + value loss - entropy bonus
                unclipped = ratio * adv[idx]
                clipped = ratio.clamp(1 - c.clip_ratio, 1 + c.clip_ratio) * adv[idx]
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = (values - ret[idx]).square().mean()
                loss = actor_loss + c.value_weight * value_loss - c.entropy_weight * entropy.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite PPO loss")
                # backward and clip gradients
                self.optimizer.zero_grad()
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), c.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                stats.append([loss.item(), entropy.mean().item(), kl.item(), float(grad)])
            if stop:
                break
        if not stats:
            raise RuntimeError("PPO did not perform any update")
        means = torch.tensor(stats).mean(0).tolist()
        return dict(zip(("loss", "entropy", "approx_kl", "grad_norm"), means),
                    minibatches=len(stats), kl_early_stop=stop)

    # save checkpoint, then replace old file
    def save(self, path, task, steps, episodes, seed, best_score):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save({"network": self.network.state_dict(),
                    "preprocessing": self.preprocessing.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "ppo_config": asdict(self.config),
                    "task_config": asdict(task), "steps": steps, "episodes": episodes,
                    "seed": seed, "best_score": list(best_score),
                    "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(path)

    # restore weights, scaling and optimizer on CPU
    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(PPOConfig(**checkpoint["ppo_config"]))
        agent.network.load_state_dict(checkpoint["network"])
        agent.preprocessing.load_state_dict(checkpoint["preprocessing"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        return agent, checkpoint