"""Record all 26 link IMUs during a fixed-gait climb and plot them.

Run from snake_rl_project: python -m residual_climbing.record_link_imus
The readings are only recorded, never fed back to the controller.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .environment import ResidualClimbEnv


def contact_links(env):
    flags = np.zeros(len(env.link_imu_names), dtype=np.uint8)
    robot_index = {int(g): i for i, g in enumerate(env.robot_geoms)}
    bumps = set(env.bump_ids[:env.active_count])
    for contact in env.data.contact:
        if contact.dist > 0:
            continue
        a, b = int(contact.geom1), int(contact.geom2)
        if a in robot_index and b in bumps:
            flags[robot_index[a]] = 1
        if b in robot_index and a in bumps:
            flags[robot_index[b]] = 1
    return flags


def record(config, output_dir, seed=400000):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    env = ResidualClimbEnv(config, enable_link_imus=True)
    reference = ResidualClimbEnv(config)
    _, initial = env.reset(seed=seed, options={"scenario": "single"})
    reference.reset(seed=seed, options={"scenario": "single"})
    dt = float(env.model.opt.timestep)
    count = env.max_episode_steps * env.physics_substeps
    links = len(env.link_imu_names)
    accelerometer = np.empty((count, links, 3), dtype=np.float32)
    gyro = np.empty_like(accelerometer)
    contacts = np.empty((count, links), dtype=np.uint8)
    com_height = np.empty(count, dtype=np.float64)
    time_s = np.empty(count, dtype=np.float64)
    index = 0
    max_qpos_error = max_ctrl_error = 0.
    control_rows = []
    original_write_control = env.controller.write_control

    def sample_previous_physics_step():
        nonlocal index
        # read the sensors from the last mj_step before writing the next control
        if env.data.time < dt / 2:
            return
        timestamp = float(env.data.time) - dt
        if index and timestamp <= time_s[index-1] + dt/2:
            return  # this substep was already recorded
        acc, angular = env.read_link_imus()
        accelerometer[index], gyro[index] = acc, angular
        contacts[index] = contact_links(env)
        com_height[index] = env._height()
        time_s[index] = timestamp
        index += 1

    def write_control_and_record(data):
        sample_previous_physics_step()
        return original_write_control(data)

    env.controller.write_control = write_control_and_record
    try:
        zero = np.zeros(env.model.nu, dtype=np.float32)
        for step in range(env.max_episode_steps):
            _, reward, terminated, truncated, info = env.step(zero)
            sample_previous_physics_step()
            _, _, ref_terminated, ref_truncated, ref_info = reference.step(zero)
            max_qpos_error = max(max_qpos_error, float(np.max(abs(env.data.qpos-reference.data.qpos))))
            max_ctrl_error = max(max_ctrl_error, float(np.max(abs(env.data.ctrl-reference.data.ctrl))))
            if (terminated, truncated) != (ref_terminated, ref_truncated):
                raise RuntimeError("IMU and reference episode outcomes differ")
            control_rows.append({"time_s": float(env.data.time), "height_gain_m": info["height_gain"],
                                 "lowest_body_surface_m": info["lowest_body_surface"],
                                 "obstacle_contacts": info["obstacle_contacts"], "reward": reward})
            if (step+1) % 200 == 0:
                print(f"t={env.data.time:.1f}s: COM gain={info['height_gain']:.3f}m, IMU samples={index}", flush=True)
            if terminated or truncated:
                break
        accelerometer, gyro, contacts = accelerometer[:index], gyro[:index], contacts[:index]
        time_s, com_height = time_s[:index], com_height[:index]
        assert np.isfinite(accelerometer).all() and np.isfinite(gyro).all()
        assert np.allclose(np.diff(time_s), dt, atol=1e-9)
        assert index == (step+1) * env.physics_substeps
        assert max_qpos_error < 1e-9 and max_ctrl_error < 1e-12
        np.savez_compressed(out / "imu_raw_1000hz.npz", time_s=time_s,
                            link_names=np.asarray(env.link_imu_names),
                            accelerometer_mps2=accelerometer, gyro_radps=gyro,
                            obstacle_contact=contacts, com_height_m=com_height)
        # small CSV at 20 Hz for a quick look; the full 1 kHz data is in the NPZ
        columns = ["time_s"]
        for name in env.link_imu_names:
            columns += [f"{name}_acc_{axis}_mps2" for axis in "xyz"]
            columns += [f"{name}_gyro_{axis}_radps" for axis in "xyz"]
        preview = np.concatenate((accelerometer, gyro), axis=2).reshape(index, -1)
        np.savetxt(out / "imu_preview_20hz.csv",
                   np.column_stack((time_s, preview))[::env.physics_substeps],
                   delimiter=",", header=",".join(columns), comments="", fmt="%.7g")
        with (out / "trajectory.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(control_rows[0]))
            writer.writeheader()
            writer.writerows(control_rows)
        contact_times = time_s[contacts.any(axis=1)]
        manifest = {
            "config": config, "seed": seed, "scenario": "single", "controller": "fixed gait; zero residual",
            "num_imus": links, "num_channels": links*6, "link_names": env.link_imu_names,
            "sample_rate_hz": 1/dt, "samples_per_channel": index,
            "sensor_time_range_s": [float(time_s[0]), float(time_s[-1])],
            "episode_seconds": float(env.data.time), "steps": step+1,
            "success": info["success"], "failure": info["failure"], "truncated": truncated,
            "height_gain_m": info["height_gain"], "lowest_body_surface_m": info["lowest_body_surface"],
            "obstacles": initial["obstacles"],
            "first_obstacle_contact_s": float(contact_times[0]) if contact_times.size else None,
            "last_obstacle_contact_s": float(contact_times[-1]) if contact_times.size else None,
            "trajectory_max_qpos_error_vs_without_imus": max_qpos_error,
            "control_max_error_vs_without_imus": max_ctrl_error,
            "sensor_frame": "Each link's own XYZ body axes, site at inertial COM position; identity site quaternion.",
            "accelerometer": "Ideal specific force R.T @ (a_world - gravity_world), m/s^2; not gravity-removed acceleration.",
            "gyro": "Ideal local angular velocity, rad/s.",
            "sampling": "Samples from the last solved physics state, timestamp data.time-dt; no extra forward calls.",
            "preview_csv": "Every 50th raw sample (20 Hz), no anti-alias filter; use NPZ for spikes or frequency analysis.",
            "external_code": "Reuses in-project three-IMU XML pattern and residual environment. No external code or new dependencies.",
            "sensor_reference": "https://mujoco.readthedocs.io/en/3.5.0/XMLreference.html#sensor-accelerometer",
        }
        (out / "summary.json").write_text(json.dumps(manifest, indent=2)+"\n")
        print(json.dumps({k:manifest[k] for k in ["num_imus","num_channels","samples_per_channel","episode_seconds","success","height_gain_m","trajectory_max_qpos_error_vs_without_imus"]},indent=2))
    finally:
        env.close()
        reference.close()
    return out


def plot(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    out = Path(directory)
    with np.load(out / "imu_raw_1000hz.npz") as data:
        t, names = data["time_s"], data["link_names"].tolist()
        acc, gyro = data["accelerometer_mps2"], data["gyro_radps"]
        contact = data["obstacle_contact"]
        height = data["com_height_m"]
    summary = json.loads((out / "summary.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # overview uses RMS per bin so short spikes still show; full waveforms are in the PDF
    block = 50
    n = len(t)//block
    acc_rms = np.sqrt(np.mean(np.sum(acc[:n*block]**2, axis=2).reshape(n,block,len(names)),axis=1)).T
    gyro_rms = np.sqrt(np.mean(np.sum(gyro[:n*block]**2, axis=2).reshape(n,block,len(names)),axis=1)).T
    contacts = contact[:n*block].reshape(n,block,len(names)).max(axis=1).T
    fig, axes = plt.subplots(4,1,figsize=(13,13),height_ratios=[1,2.5,2.5,2],layout="constrained",sharex=True)
    axes[0].plot(t,height-height[0],color="#277a61",lw=1.6)
    axes[0].set(ylabel="COM gain (m)",title=f"Fixed gait | one 6 cm bump | {len(names)} link IMUs | success={summary['success']}")
    axes[0].grid(alpha=.2)
    extent=[float(t[0]),float(t[-1]),len(names)-.5,-.5]
    for ax,values,title,unit in [(axes[1],acc_rms,"Accelerometer vector RMS (50 ms bins; includes gravity response)","m/s^2"),
                                 (axes[2],gyro_rms,"Angular velocity vector RMS (50 ms bins)","rad/s")]:
        limit=float(np.percentile(values,99))
        im=ax.imshow(values,aspect="auto",extent=extent,cmap="magma",vmin=0,vmax=limit,interpolation="nearest")
        ax.set_title(title)
        ax.set_yticks(range(len(names)),names,fontsize=8)
        fig.colorbar(im,ax=ax,label=f"{unit}; color clipped at 99th percentile",extend="max",pad=.01)
    axes[3].imshow(contacts,aspect="auto",extent=extent,cmap="Purples",vmin=0,vmax=1,interpolation="nearest")
    axes[3].set_title("Per-link physical contact with the protrusion (purple = contact within 50 ms bin)")
    axes[3].set_yticks(range(len(names)),names,fontsize=8)
    axes[3].set_xlabel("Simulation sensor time (s)")
    fig.savefig(out / "imu_overview.png",dpi=170)
    with PdfPages(out / "all_link_imu_traces.pdf") as pdf:
        pdf.savefig(fig)
        plt.close(fig)
        colors=["#2869ad","#d37d22","#2a9167"]
        for start in range(0,len(names),4):
            subset=list(range(start,min(start+4,len(names))))
            fig, axes=plt.subplots(len(subset),2,figsize=(12,10),squeeze=False,sharex=True,layout="constrained")
            fig.suptitle("Every link IMU: full-rate, unfiltered local XYZ readings",fontsize=15,fontweight="bold")
            for row,j in enumerate(subset):
                for col,(values,label) in enumerate([(acc,"Specific force (m/s^2)"),(gyro,"Angular velocity (rad/s)")]):
                    ax=axes[row,col]
                    for k,axis in enumerate("XYZ"):
                        ax.plot(t,values[:,j,k],lw=.55,color=colors[k],label=axis,rasterized=True)
                    ax.fill_between(t,0,1,where=contact[:,j]>0,transform=ax.get_xaxis_transform(),
                                    color="#c294d3",alpha=.23,lw=0,rasterized=True)
                    ax.set(title=names[j],ylabel=label,xlim=(t[0],t[-1]))
                    ax.grid(alpha=.18)
                    if row==0:ax.legend(loc="upper right",ncols=3,fontsize=8)
            for ax in axes[-1]:ax.set_xlabel("Simulation sensor time (s)")
            fig.supxlabel("Purple shading: this link contacts the protrusion. Axes are local and rotate with each link.",fontsize=10)
            pdf.savefig(fig,dpi=180)
            fig.savefig(out/f"imu_links_{start+1:02d}_{subset[-1]+1:02d}.png",dpi=130)
            plt.close(fig)
    peaks=[]
    for j,name in enumerate(names):
        peaks.append({"link":name,"max_specific_force_norm_mps2":float(np.linalg.norm(acc[:,j],axis=1).max()),
                      "max_angular_velocity_norm_radps":float(np.linalg.norm(gyro[:,j],axis=1).max()),
                      "protrusion_contact_seconds":float(contact[:,j].sum()/summary["sample_rate_hz"])})
    with (out/"per_link_summary.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(peaks[0]));writer.writeheader();writer.writerows(peaks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--seed",type=int,default=400000)
    parser.add_argument("--output-dir",default="results/fixed_gait_all_link_imus")
    parser.add_argument("--plot-only",action="store_true")
    args=parser.parse_args()
    if not args.plot_only:record(load_config(args.config),args.output_dir,args.seed)
    plot(args.output_dir)
    print(Path(args.output_dir).resolve())


if __name__=="__main__":
    main()
