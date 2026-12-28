# run the strategy several times, record the results, and then calculate the average performance. no training, no updating of the network.

import time

import numpy as np

from .training_env import make_training_env

# PPO, fixed gait or random actions on the same reset seeds
def evaluate(agent, task, episodes=5, seed=1_000_000, policy="ppo", render=False, delay=0.01):
    env = make_training_env(task, render_mode="human" if render else None)
    results = []
    try:
        fixed_action = next(i for i in range(env.action_space.n) if env.controller.gait.decode_action(i) == (0., 0.))
        for episode in range(episodes):
            obs, info = env.reset(seed=seed+episode)
            rng = np.random.default_rng(seed+episode)
            total_reward = 0.
            if render:
                with env._human_viewer.lock():
                    env._human_viewer.cam.lookat[:] = [0, 0, task.column_top/2]
                    env._human_viewer.cam.distance = 2.0
                    env._human_viewer.cam.azimuth = 135
                    env._human_viewer.cam.elevation = -15
            while True:
                if render and not env._human_viewer.is_running():
                    raise KeyboardInterrupt
                if policy == "fixed":
                    action = fixed_action
                elif policy == "random":
                    action = int(rng.integers(env.action_space.n))
                else:
                    actions, _, _ = agent.network.act(agent.preprocessing(obs), deterministic=True)
                    action = actions.item()
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if render:
                    mu = [round(x, 3) for x in info["friction_profile"].values()]
                    text = (f"{policy} | episode {episode+1}/{episodes}\n"
                            f"BLUE / YELLOW / RED mu: {mu}\n"
                            f"Boundaries: {info['band_edges'][1]:.3f}, {info['band_edges'][2]:.3f} m\n"
                            f"Gain: {info['height_gain']:.3f} / {task.target_height_gain:.3f} m\n"
                            f"Contact: {info['contact_bands']}  Seen: {info['seen_bands']}\n"
                            f"A={info['A']:.3f} phi={info['phi']:.3f}")
                    env._human_viewer.set_texts((None, None, text, ""))
                    env._human_viewer.sync()
                    time.sleep(delay)
                if terminated or truncated:
                    break
            results.append(dict(info, seed=seed+episode, policy=policy, episode_return=total_reward, truncated=truncated))
    finally:
        env.close()
    return results

# test DQN, epsilon = 0
def evaluate_dqn(agent, task, episodes=5, seed=1_000_000):
    env = make_training_env(task)
    results = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            for episode_step in range(task.max_episode_steps):
                action = agent.act(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            results.append(dict(info, seed=seed + episode, policy="dqn", episode_return=total_reward, truncated=truncated, episode_steps=episode_step + 1))
    finally:
        env.close()
    return results

# episode averages
def summarize(results):
    return {
        "episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "success_across_bands_rate": float(np.mean([r["success_across_bands"] for r in results])),
        "mean_height_gain": float(np.mean([r["height_gain"] for r in results])),
        "mean_return": float(np.mean([r["episode_return"] for r in results])),
        "mean_peak_torque": float(np.mean([r["episode_max_torque"] for r in results])),
        "mean_abs_torque": float(np.mean([r["episode_mean_abs_torque"] for r in results])),
        "mean_high_torque_fraction": float(np.mean([r["episode_high_torque_fraction"] for r in results])),
        "mean_high_torque_fraction_90": float(np.mean([r["episode_high_torque_fraction_90"] for r in results])),
        "mean_integrated_abs_torque": float(np.mean([r["episode_integrated_abs_torque"] for r in results])),
        "mean_duration": float(np.mean([r["episode_duration"] for r in results])),
    }
