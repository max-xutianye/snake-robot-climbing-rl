"""Run one Teacher or Student episode and optionally export sensor and joint traces.

Use --view for the paired dense demo or --random to generate a new obstacle layout.
"""
import argparse
import copy
import csv
import json
import secrets
import time
from pathlib import Path

# collect also sets the simulation thread counts before numpy and torch load.
from collect import DEFAULT_RUN, PROJECT, TEACHER, TEST_SUITE, case_config, episode_outcome, sample_case
import mujoco
import numpy as np
import torch

from angle_env import AngleEnv
from agents.teacher_a2c import TeacherPolicy
from agent import AngleAgent, onboard_clock
from sensors import FEATURE_NAMES, FEATURE_UNITS, LinkSensors


RANDOM_NOTICE = "Success is not guaranteed on random layouts."


def random_case(group, seed):
    if seed is None:
        seed = secrets.randbits(32)
    if group in ("any", "complex"):
        groups = ("single", "single", "dense", "sparse") if group == "any" else ("dense", "sparse")
        group = str(np.random.default_rng([seed, 0]).choice(groups))
    case = sample_case(group, seed)
    case["id"] = f"random_{group}_{seed}"
    return case


def open_viewer(env, group):
    import glfw
    from mujoco import viewer

    if not glfw.init():
        raise SystemExit("A graphical display is required for --view.")

    # The viewer runs forward dynamics on launch. Keep its state separate from the policy's sensors.
    model = copy.copy(env.model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, env.data)
    window = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    obstacle = env.obstacles[0]
    with window.lock():
        window.cam.lookat[:] = [*env.cylinder_xy, obstacle["z_m"] + (.06 if group == "single" else .20)]
        window.cam.azimuth = np.degrees(obstacle["azimuth_rad"]) + (230 if group == "single" else 188)
        window.cam.elevation = -8
        window.cam.distance = 1.33 if group == "single" else 1.65
        window.opt.geomgroup[3:] = 0
        window.opt.sitegroup[:] = 0
    window.sync()
    return window, model, data


def collect(case, reference=None, student_checkpoint=None, *, view=False):
    torch.set_num_threads(1)
    teacher_mode = student_checkpoint is None
    policy = TeacherPolicy(TEACHER, device="cpu") if teacher_mode else AngleAgent(student_checkpoint)
    if teacher_mode:
        base = policy.metadata["config"]
    else:
        base = json.loads((Path(student_checkpoint).resolve().parent / "scene_config.json").read_text())
    sim = AngleEnv(case_config(base, case), expert_observations=teacher_mode)
    window = None
    try:
        initial_info = sim.reset(seed=case["seed"], options={"scenario": "curriculum"})
        env = sim.sim
        sensor = LinkSensors(env)
        frames, labels, residuals, after = [], [], [], []
        if view:
            window, display_model, display_data = open_viewer(env, case["group"])
            if reference is None:
                model_name = "Best Teacher" if teacher_mode else "Student"
                window.set_texts((None, None, f"{model_name} | {case['group']} | seed {case['seed']}\n{RANDOM_NOTICE}", ""))
            deadline = time.monotonic()
        for _ in range(env.max_episode_steps):
            if window is not None and not window.is_running():
                return None, None
            frames.append(sensor.read())
            if teacher_mode:
                residual, command = sim.expert_command(policy)
                residuals.append(residual)
                terminated, truncated, info = sim.step_expert(residual)
            else:
                command = policy.predict(frames[-1])
                terminated, truncated, info = sim.step_angles(command)
            labels.append(command)
            after.append(env.data.ctrl.copy())
            if window is not None:
                with window.lock():
                    mujoco.mj_copyData(display_data, display_model, env.data)
                    if case["group"] == "sparse":
                        window.cam.lookat[2] = env.data.subtree_com[1, 2] + .08
                window.sync(state_only=True)
                deadline += env.control_interval
                time.sleep(max(0., deadline - time.monotonic()))
            if terminated or truncated:
                break
        outcome = episode_outcome(info)
        dt = env.control_interval
        time_s = np.arange(len(frames), dtype=float) * dt
        data = dict(input_sensors=np.stack(frames), next_servo_rad=np.stack(after),
                    time_s=time_s, feature_names=np.array(FEATURE_NAMES), feature_units=np.array(FEATURE_UNITS),
                    link_names=np.array(env.link_imu_names),
                    joint_names=np.array([env.model.joint(int(j)).name for j in env.joint_ids]))
        if teacher_mode:
            data.update(label_target_rad=np.stack(labels), expert_residual=np.stack(residuals))
        else:
            data.update(command_target_rad=np.stack(labels), onboard_clock=np.stack([onboard_clock(i) for i in range(len(frames))]))
        summary = dict(layout=case["id"], seed=case["seed"], policy="teacher" if teacher_mode else "student", outcome=outcome,
                       control_steps=len(frames), sim_duration_s=len(frames) * dt, control_interval_s=dt,
                       terminal_height_gain_m=info["height_gain"],
                       terminal_lowest_surface_m=info["lowest_body_surface"])
        if reference is None:
            summary.update(group=case["group"], exposure_D=case["exposure_D"], obstacles=initial_info["obstacles"])
        else:
            summary.update(original_steps=int(reference["control_steps"]), original_outcome=reference["outcome"])
        if teacher_mode:
            summary.update(teacher_steps=policy.model.num_timesteps, teacher_dir=str(TEACHER.relative_to(PROJECT)))
        else:
            summary["student_checkpoint"] = str(Path(student_checkpoint).resolve())
        return data, summary
    finally:
        if window is not None:
            window.close()
            # GLFW must finish closing the window before Python exits.
            while window.m is not None:
                time.sleep(.01)
        sim.close()


def export(out, data, summary):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "episode.npz", **data)
    # write inputs and commands to separate files so they don't get mixed up
    with (out / "sensors.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["step", "time_s", "link_index", "link_name", *FEATURE_NAMES])
        for t, frame in enumerate(data["input_sensors"]):
            for i, features in enumerate(frame):
                w.writerow([t, f'{data["time_s"][t]:.3f}', i, data["link_names"][i], *features])
    with (out / "commands.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        fields = ["label_target_rad", "expert_residual", "next_servo_rad"] if "expert_residual" in data else ["command_target_rad", "next_servo_rad"]
        w.writerow(["step", "time_s", "joint_index", "joint_name", *fields])
        for t, time_s in enumerate(data["time_s"]):
            for j, name in enumerate(data["joint_names"]):
                w.writerow([t, f"{time_s:.3f}", j, name, *(data[key][t, j] for key in fields)])
    schema = {
        "npz_keys": {key: {"shape": list(arr.shape), "dtype": str(arr.dtype)} for key, arr in data.items()},
        "student_input": "input_sensors[step, link, feature], raw SI measurements before issuing the next command",
        "time_s": "Time since episode reset at the start of the control interval, for indexing only",
        "control_interval_s": summary["control_interval_s"],
        "next_servo_rad": "Post-interval filtered MuJoCo actuator control, radians. Diagnostic only",
        "link_order": data["link_names"].tolist(), "joint_order": data["joint_names"].tolist(),
        "features": [{"index": i, "name": name, "unit": unit}
                     for i, (name, unit) in enumerate(zip(FEATURE_NAMES, FEATURE_UNITS))],
        "tactile": "Eight 45-degree sectors by atan2(z,y) in each link's yz plane, starting at -pi; each sums normal contact force in N. Partner identity is never used.",
        "loads": "XYZ net contact force in link axes. Normal load and tangential load sum contact normal magnitude and tangential magnitude, respectively.",
        "imu": "26 local, body-aligned accelerometers and gyros, at their link COM. Read on the control boundary, last solved physics substep. Accelerometers report specific force.",
        "joint_rows": "Row j owns outgoing joint j. Tail has no outgoing joint; its joint block is zero-filled.",
        "command_memory": "last_servo_target at t is the servo control retained on entry to the interval; tracking_error = last_servo_target - joint_angle. Frame 0 reads the reset keyframe control.",
        "use": "Evaluation episode. Keep this trace separate from fitting and model selection.",
    }
    if "expert_residual" in data:
        schema.update(training_label="label_target_rad[step, joint], warmup-blended, clipped, absolute teacher target at interval midpoint before servo filtering; radians",
                      expert_residual="Teacher-only diagnostic for the coming interval, normalized [-1,1]")
    else:
        schema.update(command_target_rad="Student's 25 absolute setpoints in radians, held across the interval before the 1 kHz servo filter",
                      onboard_clock="Three inputs computed internally by AngleAgent from its 20 Hz tick. Ordered sine phase, cosine phase, warmup fraction, as defined in agent.onboard_clock.")
    for filename, record in [("schema.json", schema), ("summary.json", summary)]:
        (out / filename).write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--layout", help="Paired test layout (default: dense_01 with --view, single_12 for export)")
    layouts.add_argument("--random", nargs="?", const="any", choices=("any", "single", "complex", "dense", "sparse"),
                         help="Use --random single for one obstacle or --random dense for three closely spaced "
                              "obstacles. Use complex for either dense or sparse spacing.")
    parser.add_argument("--seed", type=int, help="Replay the same random layout with either model")
    parser.add_argument("--student", nargs="?", const=DEFAULT_RUN / "student.pt", type=Path,
                        help="Run the bundled student or supply another student checkpoint")
    parser.add_argument("--view", action="store_true", help="Watch one live MuJoCo episode at real-time speed")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed is not None and (args.random is None or args.seed < 0):
        parser.error("--seed requires --random and a nonnegative integer")
    reference = None
    if args.random is not None:
        case = random_case(args.random, args.seed)
        print(f"Random {case['group']} trial | seed {case['seed']} | obstacle protrusion {case['exposure_D']:.3f}D. "
              f"{RANDOM_NOTICE}", flush=True)
    else:
        layout = args.layout or ("dense_01" if args.view else "single_12")
        cases = {c["id"]: c for c in json.loads((TEST_SUITE / "layouts.json").read_text())["cases"]}
        if layout not in cases:
            parser.error(f"Unknown paired layout {layout}. Valid layouts: {', '.join(cases)}")
        case = cases[layout]
        with (TEST_SUITE / "episodes.csv").open() as stream:
            reference = next(r for r in csv.DictReader(stream) if r["checkpoint"] == "best" and r["layout"] == layout)
    data, summary = collect(case, reference, args.student, view=args.view)
    if summary is None:
        print("Viewer closed before the episode finished.")
        return
    message = f"{summary['outcome']}, {summary['control_steps']} control intervals."
    if args.view or args.random is not None:
        message = f"{summary['policy']} on {summary['layout']}: {message}"
    if args.output is not None or (args.random is None and not args.view):
        prefix = "student_example" if args.student else "example"
        out = args.output or DEFAULT_RUN / f"{prefix}_{case['id']}"
        export(out, data, summary)
        message += f" Exported to {out}"
    print(message)
    if args.random is not None and summary["outcome"] in ("failure", "timeout"):
        print(f"To try a few more layouts of this type, rerun with --random {case['group']} and omit --seed.")


if __name__ == "__main__":
    main()
