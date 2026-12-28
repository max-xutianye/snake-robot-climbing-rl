# use DQN actions to initialize the PPO actor
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..ppo.agent import PPOAgent
from ..common.training_env import select_task_config

def split_episodes(data, seed):
    # split by episode, not by frame
    successful = [episode for episode in data['episodes'] if episode['success']]
    if len(successful) < 2:
        raise ValueError('Need at least two successful, distinct episodes')
    hashes = [episode['observation_hash'] for episode in successful]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Duplicate trajectories cannot be treated as independent episodes')
    order = torch.randperm(len(successful), generator=torch.Generator().manual_seed(seed)).tolist()
    count = max(1, len(order) // 5)
    return ([successful[i] for i in order[count:]],
            [successful[i] for i in order[:count]])

def tensors(episodes):
    obs = torch.cat([e['observations'] for e in episodes])
    actions = torch.cat([e['actions'] for e in episodes])
    return obs, actions

def clone_policy(data, epochs=20, seed=42, batch_size=64):
    torch.manual_seed(seed)
    train, validation = split_episodes(data, seed)
    agent = PPOAgent()
    agent.preprocessing.load_state_dict(data['preprocessing'])
    x, y = tensors(train)
    vx, vy = tensors(validation)
    x, vx = agent.preprocessing(x), agent.preprocessing(vx)
    parameters = list(agent.network.shared.parameters()) + list(agent.network.actor.parameters())
    optimizer = torch.optim.Adam(parameters, lr=3e-4)
    history = []
    for epoch in range(epochs):
        for index in torch.randperm(len(y)).split(batch_size):
            logits, _ = agent.network(x[index])
            loss = F.cross_entropy(logits, y[index])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, .5, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            logits, _ = agent.network(vx)
            history.append(dict(epoch=epoch+1, validation_loss=F.cross_entropy(logits, vy).item(),
                                validation_accuracy=(logits.argmax(-1) == vy).float().mean().item()))
        print(f"epoch={epoch+1}/{epochs} val_acc={history[-1]['validation_accuracy']:.3f}", flush=True)
    # BC trains actor only; PPO starts with V = 0
    with torch.no_grad():
        agent.network.critic.weight.zero_()
        agent.network.critic.bias.zero_()
    return agent, dict(history=history, train_seeds=[e['seed'] for e in train],
                       validation_seeds=[e['seed'] for e in validation],
                       train_frames=len(y), validation_frames=len(vy),
                       train_action_counts=torch.bincount(y, minlength=9).tolist(),
                       validation_action_counts=torch.bincount(vy, minlength=9).tolist(),
                       majority_baseline_accuracy=(vy == torch.bincount(y, minlength=9).argmax()).float().mean().item(),
                       critic_status='zero initialized; not trained',
                       low_load_expert_verified=data.get('low_load_expert_verified', False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    data = torch.load(args.data, weights_only=True, map_location='cpu')
    agent, report = clone_policy(data, args.epochs, args.seed)
    task = select_task_config('checkpoint', data['task_config'])
    agent.save(args.output / 'bc_init.pt', task, 0, 0, args.seed, (-1., -1e30, -1e30))
    report.update(teacher=data.get('teacher'), teacher_steps=data.get('teacher_steps'),
                  dataset=str(args.data.resolve()), epochs=args.epochs,
                  teacher_cost_note='teacher_steps is the saved run counter; upstream training costs must also be reported',
                  note='Offline action accuracy is not closed-loop success. PPO steps start at zero; teacher/data costs remain separate.')
    (args.output / 'bc_report.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()