"""Env variant where the policy also sees local contact info.

Contacts come straight from the simulator (the student can't see these).
History is oldest -> newest, and contact memory fades over time. Locality
is only a reward penalty, not an action mask.
"""
from copy import deepcopy

import mujoco
import numpy as np
from gymnasium import spaces

from .config import load_config
from .environment import ResidualClimbEnv


class LocalResidualClimbEnv(ResidualClimbEnv):
    """Same actions, gait and physics as the base env, plus local observations."""

    def __init__(self, config=None, render_mode=None, *, enable_link_imus=False):
        config = deepcopy(config if config is not None else load_config())
        local = config.get("local_adaptation", {})
        self.history_frames = local.get("history_frames", 6)
        self.contact_memory_s = float(local.get("contact_memory_s", .35))
        self.neighborhood_sigma_links = float(local.get("neighborhood_sigma_links", 2.))
        self.locality_penalty = float(local.get("locality_penalty", .003))
        self.activity_threshold = float(local.get("activity_threshold", .1))
        self.stall_velocity_mps = float(local.get("stall_velocity_mps", .002))
        self.recovery_contact_free_s = float(local.get("recovery_contact_free_s", 1.))
        self.saturation_penalty = float(config["reward"].get("saturation", .01))
        self.curriculum_stage = 0
        self._episode_curriculum_stage = None
        super().__init__(config, render_mode, enable_link_imus=enable_link_imus)
        self.curriculum_stages = self._curriculum_stages()
        self._build_contact_mapping()
        n_links, n_actions = len(self.body_ids), self.model.nu
        self._base_observation_size = sum(self.observation_groups.values())
        self._frame_size = 3 * n_links + n_actions
        self.observation_groups.update({
            "local_contact_velocity_action_history": self.history_frames * self._frame_size,
            "bump_contact_memory": n_links,
            "joint_locality": n_actions,
            "nearest_obstacle_link_geometry": 4 * n_links,
        })
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (sum(self.observation_groups.values()),), dtype=np.float32)
        self._history = np.zeros((self.history_frames, self._frame_size), dtype=np.float32)
        self._contact_memory = np.zeros(n_links)
        self._joint_locality = np.zeros(n_actions)
        self._cylinder_contacts = np.zeros(n_links)
        self._bump_contacts = np.zeros(n_links)
        self._history_time = None
        self._observation_failed = False
        self._time_since_bump_contact = 0.
        self._has_bump_contact = False
        self._stall_duration = 0.
        self._max_stall_duration = 0.
        self._cumulative_stall_duration = 0.
        self._max_drawdown = 0.

    def _build_contact_mapping(self):
        """Find which two links each joint connects, and link-to-link distances."""
        body_to_link = {int(body): link for link, body in enumerate(self.body_ids)}
        self._geom_to_link = {int(geom): link for link, geom in enumerate(self.robot_geoms)}
        n_links = len(self.body_ids)
        distances = np.full((n_links, n_links), np.inf)
        np.fill_diagonal(distances, 0.)
        for child, index in body_to_link.items():
            parent = int(self.model.body_parentid[child])
            while parent and parent not in body_to_link:
                parent = int(self.model.body_parentid[parent])
            if parent in body_to_link:
                distances[index, body_to_link[parent]] = 1.
                distances[body_to_link[parent], index] = 1.
        for intermediate in range(n_links):
            distances = np.minimum(distances, distances[:, intermediate, None] + distances[None, intermediate, :])
        endpoints = []
        for joint in self.joint_ids:
            child = int(self.model.jnt_bodyid[joint])
            parent = int(self.model.body_parentid[child])
            endpoints.append((body_to_link[parent], body_to_link[child]))
        self.joint_link_indices = np.asarray(endpoints, dtype=int)
        # a contact on either link next to a joint counts as distance 0
        self.joint_link_distances = np.minimum(
            distances[self.joint_link_indices[:, 0]], distances[self.joint_link_indices[:, 1]])
        self._locality_kernel = np.exp(-.5 * (self.joint_link_distances / self.neighborhood_sigma_links) ** 2)

    def _curriculum_stages(self):
        """Cap each stage at the available bump height and slot count."""
        maximum = self.config["obstacles"]["height_body_diameters"]
        default = {"height_body_diameters": maximum, "count": self.slot_count}
        return [
            {**stage, "height_body_diameters": min(float(stage["height_body_diameters"]), maximum),
             "count": min(stage["count"], self.slot_count)}
            for stage in self.config["curriculum"].get("stages", [default])
        ]

    def set_curriculum_stage(self, index):
        """Choose the stage used from the next reset on."""
        if not 0 <= index < len(self.curriculum_stages):
            raise ValueError("curriculum stage index is out of range")
        self.curriculum_stage = int(index)

    def _layout(self, scenario):
        cur = self.config["curriculum"]
        staged = scenario == "curriculum" or (scenario == "train" and cur["enabled"])
        if not staged:
            self._episode_curriculum_stage = None
            return super()._layout(scenario)
        self._episode_curriculum_stage = self.curriculum_stage
        stage = self.curriculum_stages[self.curriculum_stage]
        cfg = self.config["obstacles"]
        count = int(stage["count"])
        # curriculum episodes are never smooth, but bump positions are still random.
        # the same seed always gives the same layout
        randomize = bool(cfg["randomize_layout"] and count > 1)
        if scenario == "train" and self.np_random.random() < cur["smooth_episode_fraction"]:
            count = 0
        self._place_obstacles(count, stage["height_body_diameters"], randomize)

    def _contact_channels(self):
        cylinder = np.zeros(len(self.body_ids))
        bump = np.zeros(len(self.body_ids))
        cylinder_ids = set(self._friction_geom_ids)
        bump_ids = set(map(int, self.bump_ids[:self.active_count]))
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if a not in self._geom_to_link:
                a, b = b, a
            if a in self._geom_to_link:
                if b in cylinder_ids:
                    cylinder[self._geom_to_link[a]] = 1.
                elif b in bump_ids:
                    bump[self._geom_to_link[a]] = 1.
        return cylinder, bump

    def _link_axial_velocity(self):
        velocity = np.empty(6)
        axial = np.zeros(len(self.body_ids))
        for index, body in enumerate(self.body_ids):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                    int(body), velocity, 0)
            axial[index] = velocity[5]  # z is the pole axis
        return axial

    def _nearby_geometry(self):
        geometry = np.zeros((len(self.body_ids), 4))
        if self.obstacles:
            centers = np.array([obstacle["center"] for obstacle in self.obstacles])
            for index, body in enumerate(self.body_ids):
                offsets = centers - self.data.xipos[body]
                nearest = offsets[np.argmin(np.linalg.norm(offsets, axis=1))]
                geometry[index, :3] = self.data.xmat[body].reshape(3, 3).T @ nearest
                geometry[index, 3] = 1.
        return geometry.ravel()

    def _observation(self, com_velocity):
        base = super()._observation(com_velocity)
        cylinder, bump = self._contact_channels()
        frame = np.r_[cylinder, bump, self._link_axial_velocity(), self.previous_action]
        geometry = self._nearby_geometry()
        if not (np.isfinite(base).all() and np.isfinite(frame).all() and np.isfinite(geometry).all()):
            self._observation_failed = True
            # obs went bad: return the last good one, the step will end the episode
            return getattr(self, "_last_residual_obs", np.zeros(self.observation_space.shape, dtype=np.float32)).copy()
        now = float(self.data.time)
        if self._history_time is None:
            self._history[:] = frame
            self._contact_memory[:] = bump
            self._history_time = now
        elif now > self._history_time:
            dt = now - self._history_time
            self._history[:-1] = self._history[1:]
            self._history[-1] = frame
            self._contact_memory[:] = np.maximum(bump, self._contact_memory * np.exp(-dt / self.contact_memory_s))
            self._time_since_bump_contact = 0. if np.any(bump) else self._time_since_bump_contact + dt
            self._history_time = now
        self._cylinder_contacts, self._bump_contacts = cylinder, bump
        self._has_bump_contact = self._has_bump_contact or bool(np.any(bump))
        self._joint_locality[:] = np.max(self._locality_kernel * self._contact_memory[None, :], axis=1)
        return np.concatenate([base, self._history.ravel(), self._contact_memory,
                               self._joint_locality, geometry]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self._history.fill(0)
        self._contact_memory.fill(0)
        self._joint_locality.fill(0)
        self._cylinder_contacts.fill(0)
        self._bump_contacts.fill(0)
        self._history_time = None
        self._observation_failed = False
        self._time_since_bump_contact = 0.
        self._has_bump_contact = False
        self._stall_duration = self._max_stall_duration = self._max_drawdown = 0.
        self._cumulative_stall_duration = 0.
        observation, info = super().reset(seed=seed, options=options)
        if self._observation_failed:
            self._needs_reset = True
            raise RuntimeError("Local observation is nonfinite immediately after reset")
        return observation, info

    def _diagnostics(self, info):
        info = super()._diagnostics(info)
        action = self.previous_action
        recovery = self._has_bump_contact and self._time_since_bump_contact >= self.recovery_contact_free_s
        exposed_height = max((obstacle["height_m"] for obstacle in self.obstacles), default=0.)
        info.update(
            curriculum_stage=self._episode_curriculum_stage,
            obstacle_exposed_count=sum(obstacle["height_m"] > 0. for obstacle in self.obstacles),
            obstacle_exposed_height_m=float(exposed_height),
            obstacle_exposed_height_body_diameters=float(exposed_height / self.body_diameter),
            cylinder_contact_links=int(np.count_nonzero(self._cylinder_contacts)),
            bump_contact_links=int(np.count_nonzero(self._bump_contacts)),
            contact_memory_active_links=int(np.count_nonzero(self._contact_memory >= .1)),
            locality_mean=float(np.mean(self._joint_locality)),
            residual_active_fraction=float(np.mean(np.abs(action) >= self.activity_threshold)),
            residual_saturation_fraction=float(np.mean(np.abs(action) >= .95)),
            residual_local_energy_fraction=float(np.sum(action ** 2 * self._joint_locality)
                                                / max(float(np.sum(action ** 2)), 1.e-12)),
            residual_nonlocal_mean_abs=float(np.mean(np.abs(action) * (1. - self._joint_locality))),
            residual_recovery_eligible=bool(recovery),
            residual_no_contact_mean_abs=float(np.mean(np.abs(action))) if recovery else 0.,
            max_drawdown_m=float(self._max_drawdown),
            obstacle_stall_s=float(self._cumulative_stall_duration),
            max_obstacle_stall_s=float(self._max_stall_duration),
        )
        # replace NaN values with None so the logs stay valid JSON
        for key, value in info.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                info[key] = None
        return info

    def step(self, action):
        # use locality from before the step (what the policy saw when it acted)
        locality_before = self._joint_locality.copy()
        observation, reward, terminated, truncated, info = super().step(action)
        magnitude = np.abs(self.previous_action)
        local_cost = -self.locality_penalty * float(np.mean(magnitude * (1. - locality_before)))
        saturation_cost = -self.saturation_penalty * float(np.mean((np.maximum(0., magnitude - .8) / .2) ** 2))
        reward += local_cost + saturation_cost
        info.update(reward_locality=local_cost, reward_saturation=saturation_cost)
        if self._observation_failed:
            reward -= info.get("reward_terminal", 0.)
            info.update(success=False, failure=True, reward_terminal=-self.config["reward"]["failure"])
            reward += info["reward_terminal"]
            terminated = self._needs_reset = True
        height = info["height"]
        if height is not None:
            self._max_drawdown = max(self._max_drawdown, self._peak_height - height)
        stalled = (bool(np.any(self._bump_contacts)) and info["vertical_velocity"] is not None
                   and info["vertical_velocity"] < self.stall_velocity_mps)
        self._stall_duration = self._stall_duration + self.physics_substeps * self.model.opt.timestep if stalled else 0.
        self._max_stall_duration = max(self._max_stall_duration, self._stall_duration)
        self._cumulative_stall_duration += self.physics_substeps * self.model.opt.timestep * stalled
        return observation, float(reward), terminated, truncated, self._diagnostics(info)
