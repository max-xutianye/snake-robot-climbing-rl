# DQN obs-action pairs for BC
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import torch

from ..dqn.agent import DQNAgent
from ..common.training_env import make_training_env, select_task_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=4000000)
    parser.add_argument('--scene', choices=('checkpoint', 'transition'), default='checkpoint')
    args = parser.parse_args()
    torch.set_num_threads(1)
    agent, saved = DQNAgent.load(args.checkpoint)
    task = select_task_config('checkpoint', saved['task_config'])
    if args.scene == 'transition':
        task = replace(task, scene='transition', max_episode_steps=2400,
                       target_height_gain=1.15, boundary1_low=.8, boundary1_high=.8,
                       boundary2_low=1.1, boundary2_high=1.1, column_top=3.,
                       friction_min=.8, friction_max=.8)
        if args.episodes != 1:
            parser.error('Fixed transition scene: collect once, not repeated identical seeds')
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_training_env(task)
    episodes, summaries = [], []
    try:
        for i in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + i)
            observations, actions = [], []
            for _ in range(task.max_episode_steps):
                action = agent.act(obs)
                observations.append(torch.tensor(obs, dtype=torch.float32))
                actions.append(action)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            raw = torch.stack(observations)
            digest = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
            episode = dict(observations=raw, actions=torch.tensor(actions),
                           seed=args.seed + i, success=bool(info['success']),
                           observation_hash=digest)
            episodes.append(episode)
            summary = dict(seed=args.seed + i, steps=len(actions),
                           success=bool(info['success']), height_gain=info['height_gain'],
                           mean_abs_torque=info['episode_mean_abs_torque'],
                           squared_load=info['episode_mean_normalized_torque_squared'],
                           high_torque_fraction=info['episode_high_torque_fraction'],
                           duration=info['episode_duration'], observation_hash=digest)
            summaries.append(summary)
            print(f"episode={i+1}/{args.episodes} success={info['success']}", flush=True)
    finally:
        env.close()
    torch.save(dict(episodes=episodes, preprocessing=agent.preprocessing.state_dict(),
                    task_config=asdict(task), teacher=str(args.checkpoint.resolve()),
                    teacher_steps=saved['steps'], teacher_task_config=saved['task_config'],
                    low_load_expert_verified=False), args.output / 'demonstrations.pt')
    (args.output / 'quality.json').write_text(json.dumps(dict(
        episodes=summaries, low_load_expert_verified=False,
        note='Small interface/quality check; success alone does not establish a low-load expert.'), indent=2))

if __name__ == '__main__':
    main()