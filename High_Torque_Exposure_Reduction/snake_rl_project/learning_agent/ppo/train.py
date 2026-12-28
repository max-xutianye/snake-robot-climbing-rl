# timesteps count gym actions, not mujoco physics steps

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import torch

from ...neural_network import ObservationPreprocessor
from ..common.evaluation import evaluate, summarize
from ..common.utils import log_json
from .agent import PPOAgent, PPOConfig
from ..common.training_env import make_training_env, TaskConfig, select_task_config, training_torque_weight

def main():
    # terminal settings
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "runs" / datetime.now().strftime("ppo_%Y%m%d_%H%M%S"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--finetune", type=Path)
    parser.add_argument("--ramp-steps", type=int, default=0)
    parser.add_argument("--scene", choices=("friction", "transition", "transition_randomized"))
    parser.add_argument("--success-bonus", type=float)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--reward-mode", choices=("original", "torque_low", "torque_high"), default="original")
    args = parser.parse_args()
    if args.resume and args.finetune:
        parser.error("Choose resume or finetune")
    if args.resume and (args.scene is not None or args.success_bonus is not None):
        parser.error("Resume restores the saved scene and reward")
    if args.ramp_steps < 0 or (args.ramp_steps and not args.finetune):
        parser.error("A non-negative ramp is available with --finetune")
    if args.rollout_steps < 2:
        parser.error("Use at least two steps per rollout")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    steps = episodes = 0
    best_score = (-1., -1e30, -1e30)
    weights = {"original": 0.0, "torque_low": 0.1, "torque_high": 0.4}
    task = TaskConfig(max_episode_steps=args.max_episode_steps, torque_l2_weight=weights[args.reward_mode])
    agent = PPOAgent(PPOConfig(rollout_steps=args.rollout_steps))
    # load checkpoint
    if args.resume:
        if args.reward_mode != "original":
            parser.error("Resume restores the saved reward; omit --reward-mode")
        agent, checkpoint = PPOAgent.load(args.resume)
        task = select_task_config("checkpoint", checkpoint["task_config"])
        steps, episodes, args.seed = checkpoint["steps"], checkpoint["episodes"], checkpoint["seed"]
        best_score = tuple(checkpoint["best_score"])
        torch.set_rng_state(checkpoint["torch_rng"])
    if args.finetune:
        agent, checkpoint = PPOAgent.load(args.finetune)
        source_task = select_task_config("checkpoint", checkpoint["task_config"])
        steps = checkpoint["steps"]
        task = replace(source_task, torque_l2_weight=weights[args.reward_mode],
                       torque_ramp_start=steps, torque_ramp_steps=args.ramp_steps,
                       torque_ramp_initial=source_task.torque_l2_weight)
        if args.total_timesteps < steps + args.ramp_steps:
            parser.error("Training budget must cover the ramp")
        # keep weights/optimizer/scaling, reset sampling seed
        torch.manual_seed(args.seed)
    if args.total_timesteps <= steps:
        parser.error("total-timesteps must exceed the checkpoint's step count")
    if args.scene in ('transition', 'transition_randomized'):
        task = replace(task, scene=args.scene, max_episode_steps=2400, target_height_gain=1.15,
                       boundary1_low=.8, boundary1_high=.8, boundary2_low=1.1,
                       boundary2_high=1.1, column_top=3., friction_min=.8, friction_max=.8)
    elif args.scene == 'friction' and task.scene != 'friction':
        parser.error("Start from a friction checkpoint to use the friction scene")
    if args.success_bonus is not None:
        task = replace(task, success_bonus=args.success_bonus)
    args.output.mkdir(parents=True, exist_ok=False)
    # save config
    config = {"task": asdict(task), "ppo": asdict(agent.config), "seed": args.seed,
              "target_steps": args.total_timesteps, "resume": str(args.resume) if args.resume else None,
              "finetune": str(args.finetune.resolve()) if args.finetune else None,
              "python": sys.version, "versions": {name: importlib.metadata.version(name)
                  for name in ("torch", "numpy", "mujoco", "gymnasium")}}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = make_training_env(task)
    started = time.monotonic()
    start_steps = steps
    next_eval = steps + args.eval_every
    episode_return = 0.
    interrupted = False
    try:
        if not args.resume and not args.finetune:
            agent.preprocessing = ObservationPreprocessor(
                gait_config=env.controller.gait.config,
                observation_config=env.controller.observations.config,
                torque_scale=env.torque_scale)
        obs, _ = env.reset(seed=args.seed+episodes)
        # collect rollout
        while steps < args.total_timesteps:
            batch = {key: [] for key in ("observations", "actions", "log_probs", "values",
                                        "rewards", "next_values", "terminated", "truncated")}
            length = min(agent.config.rollout_steps, args.total_timesteps-steps)
            for _ in range(length):
                env.torque_weight = training_torque_weight(task, steps + 1)
                inputs = agent.preprocessing(obs)
                actions, logp, values = agent.network.act(inputs)
                next_obs, reward, terminated, truncated, info = env.step(actions.item())
                # termination: V = 0; timeout: keep V
                with torch.no_grad():
                    next_value = (torch.zeros(1) if terminated else
                                  agent.network(agent.preprocessing(next_obs))[1])
                row = dict(observations=inputs[0], actions=actions[0], log_probs=logp[0],
                           values=values[0], rewards=torch.tensor(reward, dtype=torch.float32),
                           next_values=next_value[0], terminated=torch.tensor(terminated),
                           truncated=torch.tensor(truncated))
                for key, value in row.items():
                    batch[key].append(value)
                steps += 1
                episode_return += reward
                obs = next_obs
                # end episode
                if terminated or truncated:
                    log_json(args.output / "episodes.jsonl", dict(info, training_step=steps,
                             episode=episodes, episode_return=episode_return, truncated=truncated))
                    episodes += 1
                    episode_return = 0.
                    obs, _ = env.reset(seed=args.seed+episodes)
            # update PPO
            stats = agent.update({key: torch.stack(value) for key, value in batch.items()})
            fps = (steps-start_steps) / max(time.monotonic()-started, 1e-6)
            stats.update(steps=steps, episodes=episodes, steps_per_second=fps,
                         torque_weight=env.torque_weight)
            log_json(args.output / "updates.jsonl", stats)
            print(f"step={steps}/{args.total_timesteps} loss={stats['loss']:.4f} "
                  f"speed={fps:.1f} steps/s", flush=True)
            # save after update
            agent.save(args.output / "latest.pt", task, steps, episodes, args.seed, best_score)
            # test and keep best model
            if steps >= next_eval or steps == args.total_timesteps:
                metrics = summarize(evaluate(agent, task, args.eval_episodes, seed=1_000_000))
                log_json(args.output / "validation.jsonl", dict(metrics, steps=steps))
                print(f"test success={metrics['success_rate']:.2f} "
                      f"torque={metrics['mean_abs_torque']:.2f} Nm", flush=True)
                score = (metrics["success_across_bands_rate"], metrics["mean_height_gain"], metrics["mean_return"])
                if score > best_score:
                    best_score = score
                    agent.save(args.output / "best.pt", task, steps, episodes, args.seed, best_score)
                agent.save(args.output / f"step_{steps:07d}.pt", task, steps, episodes, args.seed, best_score)
                agent.save(args.output / "latest.pt", task, steps, episodes, args.seed, best_score)
                next_eval = steps + args.eval_every
        agent.save(args.output / "final.pt", task, steps, episodes, args.seed, best_score)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopped. Resume latest.pt; unfinished rollout not saved.")
    finally:
        env.close()
    if not interrupted:
        elapsed = time.monotonic()-started
        print(f"Done: {steps-start_steps} new steps, {elapsed:.1f} s")

if __name__ == "__main__":
    main()