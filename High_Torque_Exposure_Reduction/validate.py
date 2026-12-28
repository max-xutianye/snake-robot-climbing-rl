# a simple validation/testing code that shows the functioning of the model
import argparse
import json
from pathlib import Path
import time
import torch

from snake_rl_project.learning_agent.dqn.agent import DQNAgent
from snake_rl_project.learning_agent.ppo.agent import PPOAgent
from snake_rl_project.learning_agent.common.training_env import make_training_env, select_task_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', choices=['dqn', 'ppo', 'dqn_bc_ppo'], default='dqn_bc_ppo')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--seed', type=int, default=8000000)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--delay', type=float, default=.01)
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = {'dqn': 'dqn_torque.pt', 'ppo': 'ppo_torque.pt', 'dqn_bc_ppo': 'dqn_bc_ppo.pt'}
    path = args.checkpoint or Path(__file__).resolve().parent / 'models' / names[args.agent]
    agent, saved = (DQNAgent if args.agent == 'dqn' else PPOAgent).load(path)
    agent.network.eval()
    task = select_task_config('checkpoint', saved['task_config'])
    env = make_training_env(task, render_mode='human' if args.render else None)
    total = 0.
    try:
        obs, info = env.reset(seed=args.seed)
        if args.render:
            with env._human_viewer.lock():
                env._human_viewer.cam.lookat[:] = [0, 0, .85 if task.scene != 'friction' else .45]
                env._human_viewer.cam.distance = 2.65 if task.scene != 'friction' else 1.9
                env._human_viewer.cam.azimuth = 135
                env._human_viewer.cam.elevation = -10
        with torch.no_grad():
            for _ in range(task.max_episode_steps):
                if args.render and not env._human_viewer.is_running():
                    print('Validation interrupted')
                    return
                action = (agent.act(obs) if args.agent == 'dqn' else agent.network.act(agent.preprocessing(obs), deterministic=True)[0].item())
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                if args.render:
                    env._human_viewer.sync()
                    time.sleep(args.delay)
                if terminated or truncated:
                    break
        result = dict(agent=args.agent, scene=task.scene, seed=args.seed,
                      success=bool(info['success']), truncated=bool(truncated),
                      height_gain=info['height_gain'], duration_s=info['episode_duration'],
                      mean_torque_Nm=info['episode_mean_abs_torque'],
                      integrated_torque_Nm_s=info['episode_integrated_abs_torque'],
                      high_load_percent_80=100*info['episode_high_torque_fraction'],
                      high_load_percent_90=100*info['episode_high_torque_fraction_90'],
                      high_load_seconds_per_joint_80=info['episode_high_torque_seconds_per_joint'],
                      high_load_seconds_per_joint_90=info['episode_high_torque_seconds_per_joint_90'],
                      peak_torque_Nm=info['episode_max_torque'], episode_return=total)
        print(json.dumps(result, indent=2))
    finally:
        env.close()

if __name__ == '__main__':
    main()
