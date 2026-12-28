# load DQN and test on fixed seeds
import argparse
import json
from pathlib import Path

import torch

from .agent import DQNAgent
from ..common.training_env import select_task_config
from ..common.evaluation import evaluate_dqn, summarize

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=5000000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    torch.set_num_threads(1)
    agent, saved = DQNAgent.load(args.checkpoint)
    task = select_task_config('checkpoint', saved['task_config'])
    results = evaluate_dqn(agent, task, args.episodes, args.seed)
    report = dict(checkpoint=str(args.checkpoint.resolve()), summary=summarize(results), episodes=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report['summary'], indent=2), flush=True)

if __name__ == '__main__':
    main()