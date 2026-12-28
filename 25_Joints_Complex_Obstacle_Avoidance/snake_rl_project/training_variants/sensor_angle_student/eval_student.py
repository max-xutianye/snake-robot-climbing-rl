"""Test the student on its own on the dev or test layouts."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from collect import TEST_SUITE, case_config, cases_for, episode_outcome
from agent import AngleAgent
from angle_env import AngleEnv
from sensors import LinkSensors
import numpy as np
import torch


def paired_cases(split, run):
    if split == "dev":
        cases = cases_for("val")
        for case in cases:
            with np.load(run / "data" / "val" / (case["id"] + ".npz"), allow_pickle=False) as data:
                case["teacher_outcome"] = str(data["outcome"])
                case["teacher_steps"] = len(data["time_s"])
        return cases
    cases = json.loads((TEST_SUITE / "layouts.json").read_text())["cases"]
    with (TEST_SUITE / "episodes.csv").open() as stream:
        expert = {r["layout"]: r for r in csv.DictReader(stream) if r["checkpoint"] == "best"}
    for case in cases:
        ref = expert[case["id"]]
        case["teacher_outcome"] = ref["outcome"]
        case["teacher_steps"] = int(ref["control_steps"])
    return cases


def start_worker(model, config):
    global policy, scene_config
    torch.set_num_threads(1)
    policy = AngleAgent(model)
    scene_config = config


def rollout(case):
    env = AngleEnv(case_config(scene_config, case), expert_observations=False)
    try:
        info = env.reset(seed=case["seed"], options={"scenario": "curriculum"})
        sim = env.sim
        thresholds = np.array([o["z_m"] for o in info["obstacles"]]) + sim.bump_size[2] + sim.config["obstacles"]["traversal_clearance_m"]
        policy.reset()
        sensors = LinkSensors(sim)
        peak_gain, max_cleared = 0., 0
        for step in range(1, sim.max_episode_steps + 1):
            angles = policy.predict(sensors.read())
            terminated, truncated, info = env.step_angles(angles)
            if info["height_gain"] is not None:
                peak_gain = max(peak_gain, info["height_gain"])
            lowest = info["lowest_body_surface"]
            cleared = int(np.count_nonzero(lowest >= thresholds)) if lowest is not None else 0
            max_cleared = max(max_cleared, cleared)
            if terminated or truncated:
                break
        outcome = episode_outcome(info)
        return dict(layout=case["id"], group=case["group"], seed=case["seed"], exposure_D=case["exposure_D"],
                    outcome=outcome, control_steps=step, elapsed_s=step * sim.control_interval,
                    teacher_outcome=case["teacher_outcome"], teacher_control_steps=case["teacher_steps"],
                    max_steps=sim.max_episode_steps, obstacle_count=len(thresholds),
                    max_fully_cleared=max_cleared, final_fully_cleared=cleared,
                    peak_height_gain_m=peak_gain, final_height_gain_m=info["height_gain"],
                    final_lowest_surface_m=lowest, required_clearance_z_m=float(thresholds.max()),
                    terminated=bool(terminated), truncated=bool(truncated),
                    env_success=bool(info["success"]), env_failure=bool(info["failure"]))
    finally:
        env.close()


def summarize(rows):
    groups = {}
    for group in ("single", "dense", "sparse", "all"):
        sub = [r for r in rows if group == "all" or r["group"] == group]
        student = Counter(r["outcome"] for r in sub)
        teacher = Counter(r["teacher_outcome"] for r in sub)
        groups[group] = dict(n=len(sub), student_successes=student["success"], student_rate=student["success"]/len(sub),
                             student_failures=student["failure"], student_timeouts=student["timeout"],
                             teacher_successes=teacher["success"], teacher_rate=teacher["success"]/len(sub),
                             teacher_failures=teacher["failure"], teacher_timeouts=teacher["timeout"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    model = args.model.resolve()
    config = json.loads((model.parent / "scene_config.json").read_text())
    cases = paired_cases(args.split, model.parent)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(model, config)) as pool:
        jobs = [pool.submit(rollout, c) for c in sorted(cases, key=lambda c: c["group"] != "sparse")]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(f'{len(rows)}/{len(cases)} {row["layout"]} {row["outcome"]} ({row["control_steps"]} steps)', flush=True)
    rows.sort(key=lambda r: r["seed"])
    groups = summarize(rows)
    report = dict(model=str(model), split=args.split, teacher_steps=301056, control_rate_Hz=20,
                  groups=groups, episodes=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(groups), flush=True)


if __name__ == "__main__":
    main()
