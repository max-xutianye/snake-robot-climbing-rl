"""Compare the fixed gait and the trained residual policy on the same bump layouts."""
import argparse
import csv
import json
from pathlib import Path
import time
from copy import deepcopy

import numpy as np
from .config import load_config
from .factory import make_environment


def evaluate(config, checkpoint, output_dir, seeds, scenarios, render=False, reference_checkpoint=None):
    from experiments.config import save_json
    policy = None
    if checkpoint:
        from agents.teacher_a2c import TeacherPolicy
        policy = TeacherPolicy(checkpoint)  # the same loader works for continuous actions
    reference_policy = None
    reference_config = None
    if reference_checkpoint:
        from agents.teacher_a2c import TeacherPolicy
        reference_policy = TeacherPolicy(reference_checkpoint)
        reference_config = deepcopy(reference_policy.metadata["config"])
        # same physical task, but keep the reference model's own observation format
        for group in ("environment", "obstacles"):
            reference_config[group] = deepcopy(config[group])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    episodes = []
    env = make_environment(config, render_mode="human" if render else None)
    reference_env = None
    try:
        if reference_policy:
            reference_env = make_environment(reference_config, render_mode="human" if render else None)
        for predictor, task in ((policy, env), (reference_policy, reference_env)):
            if predictor and predictor.model.observation_space.shape != task.observation_space.shape:
                raise ValueError("Checkpoint observation shape does not match config; retain its saved profile and history size")
        modes = [("fixed", None, env)]
        if policy:
            modes.append(("residual", policy, env))
        if reference_policy:
            modes.append(("reference", reference_policy, reference_env))
        for scenario in scenarios:
            for seed in seeds:
                matched_layout = None
                for mode, predictor, task in modes:
                    obs, initial_info = task.reset(seed=seed, options={"scenario": scenario})
                    if matched_layout is None:
                        matched_layout = initial_info["obstacles"]
                    elif initial_info["obstacles"] != matched_layout:
                        raise RuntimeError("Paired evaluation layouts differ")
                    total, rows, contact_steps = 0., [], 0
                    peak_height = initial_info["height"]
                    max_drawdown, stall_s = 0., 0.
                    contact_free_s = 0.
                    recovery_residuals = []
                    for step in range(task.max_episode_steps):
                        started = time.perf_counter()
                        action = predictor.predict(obs) if predictor else np.zeros(task.model.nu)
                        obs, reward, terminated, truncated, info = task.step(action)
                        # after a numerical failure some info may be missing; fill in safe defaults
                        for key, fallback in (("height", peak_height), ("height_gain", 0.),
                                              ("vertical_velocity", 0.), ("mean_abs_torque", 0.)):
                            if info.get(key) is None or not np.isfinite(info[key]):
                                info[key] = fallback
                        total += reward
                        contact_steps += int(info["obstacle_contacts"] > 0)
                        peak_height = max(peak_height, info["height"])
                        max_drawdown = max(max_drawdown, peak_height-info["height"])
                        dt = task.physics_substeps * task.model.opt.timestep
                        stall_s += dt * (info["obstacle_contacts"] > 0 and info["vertical_velocity"] < config.get("local_adaptation", {}).get("stall_velocity_mps", .002))
                        contact_free_s = 0. if info["obstacle_contacts"] else contact_free_s + dt
                        if contact_steps and contact_free_s >= config.get("local_adaptation", {}).get("recovery_contact_free_s", 1.0):
                            recovery_residuals.append(float(np.mean(np.abs(action))))
                        rows.append({"time_s": float(task.data.time), "height_m": info["height"],
                                     "height_gain_m": info["height_gain"],
                                     "velocity_mps": info["vertical_velocity"],
                                     "mean_abs_torque_Nm": info["mean_abs_torque"],
                                     "residual_mean_abs": info["residual_mean_abs"],
                                     "residual_active_fraction": float(np.mean(np.abs(action) >= config.get("local_adaptation", {}).get("activity_threshold", .1))),
                                     "residual_saturation_fraction": float(np.mean(np.abs(action) >= .95)),
                                     "max_drawdown_m": max_drawdown, "obstacle_stall_s": stall_s,
                                     "obstacle_contacts": info["obstacle_contacts"], "reward": reward})
                        rows[-1].update({f"residual_joint_{j+1}": float(value)
                                         for j, value in enumerate(action)})
                        if render:
                            time.sleep(max(0, task.control_interval - (time.perf_counter()-started)))
                        if terminated or truncated:
                            break
                    with (out / f"{scenario}_{seed}_{mode}.csv").open("w") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                    result = {"scenario": scenario, "seed": seed, "mode": mode,
                              "success": info["success"], "failure": info["failure"],
                              "truncated": truncated, "steps": step+1, "reward": total,
                              "height_gain_m": info["height_gain"],
                              "obstacle_contact_steps": contact_steps,
                              "mean_residual_abs": float(np.mean([r["residual_mean_abs"] for r in rows])),
                              "mean_residual_active_fraction": float(np.mean([r["residual_active_fraction"] for r in rows])),
                              "mean_residual_saturation_fraction": float(np.mean([r["residual_saturation_fraction"] for r in rows])),
                              "max_drawdown_m": max_drawdown, "obstacle_stall_s": float(stall_s),
                              "recovery_residual_mean_abs": float(np.mean(recovery_residuals)) if recovery_residuals else None,
                              "lowest_body_surface_m": info["lowest_body_surface"],
                              "traversal_height_m": info["traversal_height"],
                              "obstacles": initial_info["obstacles"]}
                    episodes.append(result)
                    print(f"{scenario} seed={seed} {mode}: gain={info['height_gain']:.3f} m, "
                          f"success={info['success']}, failure={info['failure']}, "
                          f"contact_steps={contact_steps}", flush=True)
        save_json(out / "evaluation.json", {"config": config, "checkpoint": checkpoint,
                  "reference_checkpoint": reference_checkpoint, "reference_config": reference_config, "episodes": episodes,
                  "note": "Identical seeds give matched layouts. Smooth/fixed single layouts repeat across seeds; "
                          "a smoke checkpoint is not evidence of learned traversal."})
    finally:
        env.close()
        if reference_env is not None:
            reference_env.close()
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Omit for fixed gait only")
    parser.add_argument("--reference-checkpoint", help="Also compare a previous agent on matched layouts, using its saved observation format")
    parser.add_argument("--config", help="Optional task override; otherwise use checkpoint's saved config")
    parser.add_argument("--output-dir", default="results/residual_evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[400000, 400001, 400002])
    parser.add_argument("--scenarios", nargs="+", choices=["smooth", "single", "multiple"],
                        default=["smooth", "single", "multiple"])
    parser.add_argument("--height-body-diameters", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    saved_config = (json.loads((Path(args.checkpoint) / "metadata.json").read_text())["config"]
                    if args.checkpoint else None)
    config = load_config(args.config, base=saved_config)
    if args.height_body_diameters is not None:
        config["obstacles"]["height_body_diameters"] = args.height_body_diameters
    if args.max_steps is not None:
        config["environment"]["max_episode_steps"] = args.max_steps
    evaluate(config, args.checkpoint, args.output_dir, args.seeds, args.scenarios, args.render,
             args.reference_checkpoint)


if __name__ == "__main__":
    main()
