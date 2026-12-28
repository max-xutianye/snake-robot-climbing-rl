# training column: random friction and boundaries
# temporary XML, original A model unchanged

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from ...c_environment.snake_climb_env import SnakeClimbEnv
from ...b_controller import SnakeControllerInterface
from ...b_controller.gait_controller import GaitConfig

@dataclass(frozen=True)
class TaskConfig:
    max_episode_steps: int = 1000
    # keep space above COM for the upper part of the snake
    target_height_gain: float = 0.60

    # two boundaries divide the column into three bands
    boundary1_low: float = 0.28
    boundary1_high: float = 0.32
    boundary2_low: float = 0.58
    boundary2_high: float = 0.62
    column_top: float = 0.90

    # friction range and training gait limits
    friction_min: float = 0.2
    friction_max: float = 0.9
    A_bounds: tuple[float, float] = (0.64, 0.76)
    phi_bounds: tuple[float, float] = (0.035, 0.075)
    # extra torque cost per second
    torque_l2_weight: float = 0.0
    torque_ramp_start: int = 0
    torque_ramp_steps: int = 0
    torque_ramp_initial: float = 0.0
    scene: str = 'friction'
    success_bonus: float = 5.0
    transition_delta_min: float = .005
    transition_delta_max: float = .015
    transition_mu_min: float = .6
    transition_mu_max: float = 1.

def make_training_env(task, render_mode=None):
    if task.scene == 'transition_randomized':
        from .randomized_transition import RandomizedTransitionEnv
        return RandomizedTransitionEnv(task, render_mode=render_mode)
    if task.scene == 'transition':
        from .probe_transition import TransitionProbeEnv
        return TransitionProbeEnv(task, render_mode=render_mode)
    if task.scene != 'friction':
        raise ValueError('Unknown scene')
    return FrictionClimbEnv(task, render_mode=render_mode)

def training_torque_weight(task, step):
    if task.torque_ramp_steps <= 0:
        return task.torque_l2_weight
    fraction = np.clip((step - task.torque_ramp_start) / task.torque_ramp_steps, 0., 1.)
    return float(task.torque_ramp_initial + fraction *
                 (task.torque_l2_weight - task.torque_ramp_initial))

def select_task_config(scene="checkpoint", saved_config=None):
    # checkpoint: saved task; balanced: random boundaries; equal: 0.3 m bands
    # old checkpoints without gait bounds used the original B limits
    bounds = {} if saved_config is None else dict(
        A_bounds=tuple(saved_config.get('A_bounds', (0.68, 0.72))),
        phi_bounds=tuple(saved_config.get('phi_bounds', (0.045, 0.065))))
    if scene == "checkpoint":
        return TaskConfig(**dict(saved_config, **bounds)) if saved_config is not None else TaskConfig()
    if scene == "balanced":
        return replace(TaskConfig(), **bounds)
    if scene == "equal":
        return replace(TaskConfig(), boundary1_low=.30, boundary1_high=.30,
                       boundary2_low=.60, boundary2_high=.60, **bounds)
    raise ValueError(f"Unknown scene: {scene}")

class FrictionClimbEnv(SnakeClimbEnv):
    def __init__(self, task=None, render_mode=None):
        self.task = task or TaskConfig()
        self.torque_weight = self.task.torque_l2_weight
        c = self.task
        self._load_samples = None
        self.source = Path(__file__).resolve().parents[2] / "a_simulator/helix_three_band_scene.xml"
        self._temporary_scene = TemporaryDirectory(prefix="snake_ppo_")
        self.scene_path = Path(self._temporary_scene.name) / "training.xml"
        self.band_edges = [0., (c.boundary1_low+c.boundary1_high)/2,
                           (c.boundary2_low+c.boundary2_high)/2, c.column_top]
        self.seen_bands = set()
        self.contact_bands = set()
        try:
            self._write_scene()
            super().__init__(scene=self.scene_path, render_mode=render_mode,
                             max_episode_steps=c.max_episode_steps,
                             target_height_gain=c.target_height_gain,
                             friction_min=c.friction_min, friction_max=c.friction_max)
            # training A, phi bounds
            gait = GaitConfig(A_bounds=tuple(c.A_bounds), phi_bounds=tuple(c.phi_bounds))
            self.controller = SnakeControllerInterface(gait_config=gait)
            self.reward_config = replace(self.reward_config, success_bonus=c.success_bonus)
        except Exception:
            self._temporary_scene.cleanup()
            raise

    # set band positions and half-heights
    def _write_scene(self):
        tree = ET.parse(self.source)
        compiler = tree.getroot().find("compiler")
        compiler.set("meshdir", str((self.source.parent / compiler.get("meshdir", ".")).resolve()))
        for i, (low, high) in enumerate(zip(self.band_edges[:-1], self.band_edges[1:]), 1):
            geom = tree.getroot().find(f".//geom[@name='cylinder_band_{i}']")
            pos = geom.get("pos").split()
            pos[2] = str((low+high)/2)
            radius = geom.get("size").split()[0]
            geom.set("pos", " ".join(pos))
            geom.set("size", f"{radius} {(high-low)/2}")
        tree.write(self.scene_path, encoding="utf-8", xml_declaration=True)

    # new boundaries for each episode
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        c = self.task
        self.band_edges = [0., float(self.np_random.uniform(c.boundary1_low, c.boundary1_high)),
                           float(self.np_random.uniform(c.boundary2_low, c.boundary2_high)), c.column_top]
        # close old renderer
        super().close()
        self._write_scene()
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self._load_limits = np.max(np.abs(self.model.actuator_forcerange), axis=1)
        self._load_samples = None
        self._episode_load = np.zeros(4)
        self._episode_load_count = 0
        self._episode_l2_cost = 0.0
        self._episode_original_return = 0.0
        self._friction_geom_ids = tuple(self.model.geom(name).id for name in self._friction_geom_names)
        self._band_for_geom = {gid: i for i, gid in enumerate(self._friction_geom_ids, 1)}
        self.seen_bands = set()
        self.contact_bands = set()
        # continue RNG for friction
        obs, info = super().reset(seed=None, options=options)
        self._after_physics_step()
        return obs, self._contact_info(info)

    def step(self, action):
        self._load_samples = []
        try:
            obs, reward, terminated, truncated, info = super().step(action)
            samples = np.asarray(self._load_samples)
        finally:
            self._load_samples = None
        # mean torque, squared ratio, 80% and 90% load
        duration = len(samples) * float(self.model.opt.timestep)
        cost = self.torque_weight * duration * float(samples[:, 1].mean())
        self._episode_load += samples.sum(axis=0)
        self._episode_load_count += len(samples)
        self._episode_l2_cost += cost
        self._episode_original_return += reward
        mean_load = self._episode_load / self._episode_load_count
        info.update(reward_torque_l2=-cost, torque_weight=float(self.torque_weight),
                    original_reward=float(reward),
                    episode_original_return=self._episode_original_return,
                    episode_torque_l2_penalty=self._episode_l2_cost,
                    episode_mean_abs_torque=float(mean_load[0]),
                    episode_mean_normalized_torque_squared=float(mean_load[1]),
                    episode_high_torque_fraction=float(mean_load[2]),
                    episode_high_torque_fraction_90=float(mean_load[3]),
                    episode_high_torque_seconds_per_joint=float(mean_load[2] * self._episode_load_count * self.model.opt.timestep),
                    episode_high_torque_seconds_per_joint_90=float(mean_load[3] * self._episode_load_count * self.model.opt.timestep),
                    episode_integrated_abs_torque=float(mean_load[0] * self.model.nu * self._episode_load_count * self.model.opt.timestep),
                    episode_duration=self._episode_load_count * float(self.model.opt.timestep))
        reward -= cost
        return obs, reward, terminated, truncated, self._contact_info(info)

    def _after_physics_step(self):
        if self._load_samples is not None:
            torque = np.abs(self.data.actuator_force)
            # C handles invalid physics as failure
            ratio = np.nan_to_num(torque / self._load_limits, nan=1., posinf=1., neginf=1.)
            torque_safe = np.nan_to_num(torque, nan=self.torque_scale,
                                       posinf=self.torque_scale, neginf=self.torque_scale)
            self._load_samples.append((float(torque_safe.mean()), float(np.mean(ratio**2)),
                                       float(np.mean(ratio >= .8)), float(np.mean(ratio >= .9))))
        # check snake-column contacts
        # floor contacts do not count
        ids = self._band_for_geom
        self.contact_bands = set()
        for con in self.data.contact:
            if con.efc_address < 0:
                continue
            g1, g2 = map(int, con.geom)
            if g1 in ids and self.model.geom_bodyid[g2] != 0:
                self.contact_bands.add(ids[g1])
            if g2 in ids and self.model.geom_bodyid[g1] != 0:
                self.contact_bands.add(ids[g2])
        self.seen_bands.update(self.contact_bands)

    # reach the target, visit all bands and still contact band 3
    def _is_success(self, height):
        return (height >= self._success_height
                and {1, 2, 3}.issubset(self.seen_bands)
                and 3 in self.contact_bands)

    # info for logs, not observation
    def _contact_info(self, info):
        info.update(band_edges=list(self.band_edges), contact_bands=sorted(self.contact_bands),
                    seen_bands=sorted(self.seen_bands),
                    target_com_height=float(self._success_height),
                    height_reached=bool(info["height"] >= self._success_height),
                    success_across_bands=bool(info["success"]))
        return info

    # close viewer and temporary scene
    def close(self):
        super().close()
        self._temporary_scene.cleanup()