# DQN training loop

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import time

import torch

from ...neural_network.preprocessing import ObservationPreprocessor
from .agent import DQNAgent, DQNConfig
from ..common.evaluation import evaluate_dqn, summarize
from ..common.utils import log_json
from ..common.training_env import make_training_env, TaskConfig, select_task_config

def main():
    # terminal settings
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "runs" / datetime.now().strftime("dqn_%Y%m%d_%H%M%S"))
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epsilon-decay-steps", type=int, default=15_000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--finetune", type=Path)
    parser.add_argument("--reward-mode", choices=('original', 'torque_low', 'torque_high'), default='original')
    args = parser.parse_args()
    config = DQNConfig(learning_starts=args.learning_starts, batch_size=args.batch_size, epsilon_decay_steps=args.epsilon_decay_steps)
    if args.total_timesteps < config.learning_starts + config.train_frequency:
        parser.error("Training budget must allow at least one optimizer update")
    # seed and environment
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    task = TaskConfig()
    source = None
    if args.finetune:
        agent, source = DQNAgent.load(args.finetune)
        task = select_task_config('checkpoint', source['task_config'])
        # refill replay with the new reward
        config = replace(config, epsilon_start=.15)
        agent.config = config
        torch.manual_seed(args.seed)
    task = replace(task, torque_l2_weight={"original": 0., "torque_low": .1, "torque_high": .4}[args.reward_mode], torque_ramp_steps=0, torque_ramp_start=0)
    env = make_training_env(task)
    steps = episodes = 0
    started = time.monotonic()
    interrupted = False
    try:
        preprocessing = ObservationPreprocessor(
            gait_config=env.controller.gait.config,
            observation_config=env.controller.observations.config, torque_scale=env.torque_scale)
        if source is None:
            agent = DQNAgent(config, preprocessing)
        # save config
        metadata = dict(algorithm="vanilla_dqn", task=asdict(task), dqn=asdict(config),
                        target_steps=args.total_timesteps, seed=args.seed,
                        source_checkpoint=str(args.finetune.resolve()) if args.finetune else None,
                        source_steps=source['steps'] if source else 0,
                        steps_note='steps count NEW interactions; source training cost is separate',
                        replay_note='fresh replay; fixed reward throughout this run',
                        versions={name: importlib.metadata.version(name)
                                  for name in ("torch", "numpy", "mujoco", "gymnasium")})
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        obs, _ = env.reset(seed=args.seed)
        total_reward = 0.0
        best_score = (-1., -1e30, -1e30)
        stats = {}
        print(f"DQN training: {args.output.resolve()}", flush=True)
        # action -> env -> replay
        while steps < args.total_timesteps:
            epsilon = agent.epsilon(steps)
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.remember(obs, action, reward, next_obs, terminated)
            steps += 1
            total_reward += reward
            obs = next_obs
            # wait for enough replay samples
            if steps >= config.learning_starts and steps % config.train_frequency == 0:
                stats = agent.update()
                log_json(args.output / "updates.jsonl", dict(stats, steps=steps, epsilon=epsilon))
            # end episode
            if terminated or truncated:
                log_json(args.output / "episodes.jsonl", dict(info, training_step=steps, episode=episodes, episode_return=total_reward, truncated=truncated))
                episodes += 1
                total_reward = 0.0
                obs, _ = env.reset(seed=args.seed + episodes)
            # progress and checkpoint
            if steps % 1000 == 0 or steps == args.total_timesteps:
                speed = steps / max(time.monotonic() - started, 1e-6)
                print(f"step={steps}/{args.total_timesteps} epsilon={epsilon:.3f} "
                      f"loss={stats.get('loss', float('nan')):.5f} "
                      f"updates={agent.updates} speed={speed:.1f} steps/s", flush=True)
                agent.save(args.output / "latest.pt", task, steps, args.seed)
            # test with fixed seeds, epsilon = 0
            if steps % args.eval_every == 0 or steps == args.total_timesteps:
                results = evaluate_dqn(agent, task, args.eval_episodes, seed=1_000_000)
                metrics = summarize(results)
                log_json(args.output / "validation.jsonl", dict(metrics, steps=steps))
                score = (metrics["success_across_bands_rate"], metrics["mean_height_gain"], metrics["mean_return"])
                if score > best_score:
                    best_score = score
                    agent.save(args.output / "best.pt", task, steps, args.seed)
                print(f"test success={metrics['success_rate']:.2f} "
                      f"torque={metrics['mean_abs_torque']:.2f} Nm", flush=True)
        agent.save(args.output / "final.pt", task, steps, args.seed)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopped. Latest saved checkpoint kept.", flush=True)
    finally:
        env.close()
    if not interrupted:
        print(f"Done: {steps} steps, {time.monotonic()-started:.1f} s", flush=True)

if __name__ == "__main__":
    main()