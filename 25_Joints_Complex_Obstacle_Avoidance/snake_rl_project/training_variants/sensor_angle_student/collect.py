"""Collect sensor frames and teacher labels (expert demos and DAgger)."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
# SB3 imports matplotlib when workers load the teacher.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/snake-angle-student-mpl")

import numpy as np
import torch
from agent import AngleAgent, onboard_clock
from angle_env import AngleEnv
from agents.teacher_a2c import TeacherPolicy
from sensors import LinkSensors, FEATURE_NAMES, FEATURE_UNITS

PROJECT = Path(__file__).resolve().parents[2]
TEACHER = PROJECT / "checkpoints/residual_local_radial_v3_success_A072_20261118/best"
DEFAULT_RUN = PROJECT / "results/sensor_angle_student_A072_20261118"
TEST_SUITE = PROJECT / "results" / TEACHER.parent.name / "paired_random_090_100D"


def sample_case(group, seed):
    rng = np.random.default_rng([seed, 1])
    case = dict(id=f"{group}_{seed}", group=group, seed=seed,
                exposure_D=float(rng.uniform(.9, 1.)), max_steps=6000 if group == "sparse" else 1800)
    if group == "single":
        case.update(first_z_m=float(rng.uniform(.315, .385)), azimuth_deg=float(rng.uniform(-180, 180)))
    return case


def cases_for(split):
    groups, start = {
        "train": (["single", "dense", "dense", "sparse"] * 8, 861000),
        "val": (["single", "dense", "sparse"] * 3, 862000),
        "dagger": (["single", "dense", "sparse"] * 6, 863000),
        "dagger2": (["single", "dense", "sparse"] * 6, 864000),
    }[split]
    return [sample_case(group, start + index) for index, group in enumerate(groups)]


def case_config(base, case):
    cfg = deepcopy(base)
    cfg["curriculum"]["stages"] = [{"count": 1 if case["group"] == "single" else 3,
                                    "height_body_diameters": case["exposure_D"]}]
    cfg["environment"]["max_episode_steps"] = case["max_steps"]
    if case["group"] == "single":
        cfg["obstacles"].update(first_height_m=case["first_z_m"], azimuth_deg=case["azimuth_deg"])
    elif case["group"] == "sparse":
        cfg["obstacles"].update(first_height_m=.5, spacing_m=1., height_jitter_m=0., spacing_jitter_m=0.)
    return cfg


def episode_outcome(info):
    if info["failure"]:
        return "failure"
    return "success" if info["success"] else "timeout"


def start_worker(model):
    global teacher, student
    torch.set_num_threads(1)
    teacher = TeacherPolicy(TEACHER, device="cpu")
    student = AngleAgent(model) if model else None


def record(case, target_dir):
    path = target_dir / (case["id"] + ".npz")
    env = AngleEnv(case_config(teacher.metadata["config"], case), expert_observations=True)
    try:
        info = env.reset(seed=case["seed"], options={"scenario": "curriculum"})
        layout_json = json.dumps(info["obstacles"], sort_keys=True)
        sensors = LinkSensors(env.sim)
        frames, labels, clocks, student_steps = [], [], [], 0
        rng = np.random.default_rng([case["seed"], 2])
        use_student = False
        if student:
            student.reset()
        for tick in range(case["max_steps"]):
            frame = sensors.read()  # read sensors before choosing the next action
            residual, absolute = env.expert_command(teacher)
            frames.append(frame)
            clocks.append(onboard_clock(tick))
            labels.append(absolute.astype(np.float32))
            if student:
                predicted = student.predict(frame)
                if tick % 30 == 0:
                    use_student = rng.random() < .75
            if use_student:
                terminated, truncated, info = env.step_angles(predicted)
                student_steps += 1
            else:
                terminated, truncated, info = env.step_expert(residual)
            if terminated or truncated:
                break
        outcome = episode_outcome(info)
        np.savez_compressed(path, sensors=np.stack(frames), clock=np.stack(clocks),
                            target_rad=np.stack(labels), feature_names=FEATURE_NAMES, feature_units=FEATURE_UNITS,
                            time_s=np.arange(len(frames)) * env.sim.control_interval,
                            group=case["group"], seed=case["seed"], exposure_D=case["exposure_D"],
                            outcome=outcome, student_steps=student_steps,
                            obstacles_json=layout_json)
        return dict(layout=case["id"], steps=len(frames), outcome=outcome, student_steps=student_steps)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--model", type=Path, help="Student used for DAgger rollouts; omit for native expert episodes")
    parser.add_argument("--round", type=int, choices=(1, 2), default=1,
                        help="DAgger round; each uses disjoint seeds and a separate data directory")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.round == 2 and args.model is None:
        parser.error("--round 2 requires a student checkpoint")
    args.run.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((TEACHER / "metadata.json").read_text())
    (args.run / "scene_config.json").write_text(json.dumps(metadata["config"], indent=2) + "\n")
    dagger_split = "dagger2" if args.round == 2 else "dagger"
    splits = [dagger_split] if args.model else ["train", "val"]
    jobs = []
    for split in splits:
        directory = args.run / split if args.model else args.run / "data" / split
        directory.mkdir(parents=True, exist_ok=True)
        jobs.extend((case, directory) for case in cases_for(split))
    jobs.sort(key=lambda item: item[0]["group"] != "sparse")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(args.model,)) as pool:
        futures = [pool.submit(record, case, directory) for case, directory in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"{i}/{len(jobs)}", row, flush=True)
    report = dict(teacher=str(TEACHER), teacher_steps=metadata["num_timesteps"], student=str(args.model) if args.model else None,
                  sample_hz=20, clock_channels=["phase_sin", "phase_cos", "warmup_fraction"],
                  episodes=sorted(rows, key=lambda row: row["layout"]))
    (args.run / (f"{dagger_split}_collection.json" if args.model else "expert_collection.json")).write_text(
        json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
