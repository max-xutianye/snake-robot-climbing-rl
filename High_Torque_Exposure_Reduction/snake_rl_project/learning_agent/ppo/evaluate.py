# load PPO and test on fixed seeds
import argparse
from pathlib import Path
import json
import torch

from .agent import PPOAgent
from ..common.training_env import select_task_config
from ..common.evaluation import evaluate, summarize

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3000000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new name")
    torch.set_num_threads(1)
    agent, checkpoint = PPOAgent.load(args.checkpoint)
    task = select_task_config("checkpoint", checkpoint["task_config"])
    results = evaluate(agent, task, args.episodes, args.seed)
    summary = summarize(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(dict(checkpoint=str(args.checkpoint.resolve()), summary=summary, episodes=results), file, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()