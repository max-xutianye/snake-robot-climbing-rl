"""Climbing env with bumps on the pole, built on the base env and controller.

Each bump is a mocap ellipsoid. We move it at reset instead of rebuilding
the model, and sink it into the pole to set how far it sticks out.
"""
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from gymnasium import spaces

from .config import ROOT, load_config

# needed so the original relative imports work
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from snake_rl_project.c_environment.snake_climb_env import SnakeClimbEnv
from snake_rl_project.b_controller.controller_interface import SnakeControllerInterface
from snake_rl_project.b_controller.gait_controller import GaitConfig, RollingHelix
from snake_rl_project.b_controller.observation_builder import ObservationConfig


class ResidualGait(RollingHelix):
    def __init__(self, scale, num_joints=25, *, fixed_gait_A=GaitConfig.initial_A):
        self.scale = scale
        super().__init__(GaitConfig(num_joints=num_joints, initial_A=fixed_gait_A))

    def reset(self):
        super().reset()
        self.residual = np.zeros(self.config.num_joints)

    def compute_joint_targets(self, time_s):
        return super().compute_joint_targets(time_s) + self.scale * self.residual


class ResidualController(SnakeControllerInterface):
    def __init__(self, scale, num_joints=25, *, fixed_gait_A=GaitConfig.initial_A):
        super().__init__(gait_config=GaitConfig(num_joints=num_joints),
                         observation_config=ObservationConfig(num_joints=num_joints))
        self.gait = ResidualGait(scale, num_joints=num_joints, fixed_gait_A=fixed_gait_A)

    def apply_action(self, action):
        self.gait.residual = np.clip(action, -1.0, 1.0).copy()
        return self.parameters


class ResidualClimbEnv(SnakeClimbEnv):
    def __init__(self, config=None, render_mode=None, *, enable_link_imus=False):
        self.config = config or load_config()
        self.gait_deviation_penalty = float(self.config["reward"].get("gait_deviation", 0.))
        obstacle = self.config["obstacles"]
        tree = ET.parse(ROOT / "a_simulator/helix_three_band_scene.xml")
        xml = tree.getroot()
        xml.find("compiler").set("meshdir", str(ROOT / "a_simulator/meshes"))
        self.link_imu_names = []
        if enable_link_imus:
            # add an accelerometer + gyro at the COM of every link (head and tail too)
            robot_root = xml.find(".//body[@name='head']")
            sensors = ET.SubElement(xml, "sensor")
            for body in [robot_root, *robot_root.findall(".//body")]:
                name = body.get("name")
                self.link_imu_names.append(name)
                site = f"link_imu_{name}"
                ET.SubElement(body, "site", name=site,
                              pos=body.find("inertial").get("pos", "0 0 0"),
                              quat="1 0 0 0", size="0.004", group="4",
                              rgba="0.1 0.9 0.8 1")
                ET.SubElement(sensors, "accelerometer", name=f"{site}_acc", site=site)
                ET.SubElement(sensors, "gyro", name=f"{site}_gyro", site=site)
        # use the collision capsule size, not the mesh size
        radius = float(xml.find(".//geom[@name='module_1_collision']").get("size"))
        self.body_diameter = 2 * radius
        self.slot_count = int(obstacle["count"])
        self.bump_size = self.body_diameter * np.array([
            obstacle["height_body_diameters"],
            obstacle["width_body_diameters"] / 2,
            obstacle["vertical_width_body_diameters"] / 2,
        ])
        for i in range(self.slot_count):
            body = ET.SubElement(xml.find("worldbody"), "body", name=f"bump_body_{i}",
                                 mocap="true", pos="0 0 -10")
            ET.SubElement(body, "geom", name=f"bump_{i}", type="ellipsoid",
                          size=" ".join(map(str, self.bump_size)), mass="0",
                          friction=f"{self.config['environment']['friction']} .005 .0001",
                          condim="3", priority="1", rgba="0.75 0.3 0.7 1")
        settings = dict(self.config["environment"])
        friction = settings.pop("friction")
        scale = settings.pop("residual_scale_rad")
        fixed_gait_A = settings.pop("fixed_gait_A", GaitConfig.initial_A)
        with tempfile.TemporaryDirectory(prefix="snake-residual-") as directory:
            path = Path(directory) / "scene.xml"
            tree.write(path)
            super().__init__(scene=path, friction_min=friction, friction_max=friction,
                             render_mode=render_mode, **settings)
        self.controller = ResidualController(scale, num_joints=self.model.nu, fixed_gait_A=fixed_gait_A)
        if self.link_imu_names:
            self._link_imu_acc_indices = np.array([
                self.model.sensor_adr[self.model.sensor(f"link_imu_{name}_acc").id] + np.arange(3)
                for name in self.link_imu_names])
            self._link_imu_gyro_indices = np.array([
                self.model.sensor_adr[self.model.sensor(f"link_imu_{name}_gyro").id] + np.arange(3)
                for name in self.link_imu_names])
        self.joint_ids = self.model.actuator_trnid[:, 0]
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        self.robot_geoms = np.array([i for i in range(self.model.ngeom)
                                    if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
                                        or "").endswith("_collision")])
        self.robot_geom_set = set(self.robot_geoms)
        self.body_ids = self.model.geom_bodyid[self.robot_geoms]
        self.bump_ids = np.array([self.model.geom(f"bump_{i}").id for i in range(self.slot_count)], dtype=int)
        self.mocap_ids = np.array([self.model.body_mocapid[self.model.body(f"bump_body_{i}").id]
                                   for i in range(self.slot_count)], dtype=int)
        band = self._friction_geom_ids[0]
        self.cylinder_xy = self.model.geom_pos[band, :2].copy()
        self.cylinder_radius = float(self.model.geom_size[band, 0])
        # unused bumps are parked at z=-10; stop the viewer zooming out to them
        self.model.stat.center[:] = np.r_[self.cylinder_xy, 0.55]
        self.model.stat.extent = 1.2
        self.active_count = 0
        self.obstacles = []
        self.previous_action = np.zeros(self.model.nu, dtype=np.float32)
        # obs groups: joint states, previous action, gait phase, body motion,
        # contact flags, and the geometry of every bump slot
        self.observation_groups = {
            "joint_position_rad": self.model.nu,
            "joint_velocity_rad_s": self.model.nu,
            "joint_effort_Nm": self.model.nu,
            "previous_action": self.model.nu,
            "gait_sin_cos_warmup": 3,
            "body_motion": 13,
            "body_contact_flags": len(self.body_ids),
            "obstacle_geometry": 10 * self.slot_count,
        }
        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                           (sum(self.observation_groups.values()),), dtype=np.float32)

    def read_link_imus(self):
        """Read all link IMUs: accelerometer (m/s^2) and gyro (rad/s), shape [link, xyz].

        Values are in each link's own frame. They are not part of the teacher's
        observation.
        """
        return (self.data.sensordata[self._link_imu_acc_indices].copy(),
                self.data.sensordata[self._link_imu_gyro_indices].copy())

    def _randomize_friction(self):
        # use one fixed friction for all bands and bumps
        for name, geom in zip(self._friction_geom_names, self._friction_geom_ids):
            self.model.geom_friction[geom, 0] = self.friction_min
            self._friction_profile[name] = self.friction_min

    def _layout(self, scenario):
        cfg = self.config["obstacles"]
        count, randomize = self.slot_count, cfg["randomize_layout"]
        if scenario == "smooth":
            count = 0
        elif scenario == "single":
            count, randomize = min(1, count), False
        elif scenario == "train":
            if self.np_random.random() < self.config["curriculum"]["smooth_episode_fraction"]:
                count = 0
        elif scenario != "multiple":
            raise ValueError("scenario must be train, smooth, single, or multiple")
        self._place_obstacles(count, cfg["height_body_diameters"], randomize)

    def _place_obstacles(self, count, height, randomize):
        cfg = self.config["obstacles"]
        radial_height = height * self.body_diameter
        self.active_count = count
        self.obstacles = []
        self.data.mocap_pos[self.mocap_ids] = [0, 0, -10]
        self.model.geom_contype[self.bump_ids] = 0
        self.model.geom_conaffinity[self.bump_ids] = 0
        z = cfg["first_height_m"]
        if randomize:
            z += self.np_random.uniform(-cfg["height_jitter_m"], cfg["height_jitter_m"])
        for i in range(count):
            if i:
                z += cfg["spacing_m"] + (self.np_random.uniform(-cfg["spacing_jitter_m"],
                                                              cfg["spacing_jitter_m"]) if randomize else 0)
            angle = (self.np_random.uniform(-np.pi, np.pi) if randomize else
                     np.deg2rad(cfg["azimuth_deg"] + i * cfg["azimuth_step_deg"]))
            normal = np.array([np.cos(angle), np.sin(angle), 0.0])
            center = np.r_[self.cylinder_xy, z] + normal * (
                self.cylinder_radius + radial_height - self.bump_size[0])
            self.data.mocap_pos[self.mocap_ids[i]] = center
            self.data.mocap_quat[self.mocap_ids[i]] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
            # Buried stages keep their observation slots without colliding.
            self.model.geom_contype[self.bump_ids[i]] = int(height > 0.)
            self.model.geom_conaffinity[self.bump_ids[i]] = int(height > 0.)
            self.obstacles.append({"center": center.tolist(), "normal": normal.tolist(),
                                   "height_m": radial_height, "azimuth_rad": angle, "z_m": z})
        self.traversal_height = (max(o["z_m"] for o in self.obstacles) + self.bump_size[2]
                                 + cfg["traversal_clearance_m"] if count and height > 0. else -np.inf)

    def reset(self, *, seed=None, options=None):
        # base reset loads the start pose and resets the controller
        super().reset(seed=seed)
        self.previous_action.fill(0)
        self._layout((options or {}).get("scenario", "train"))
        mujoco.mj_forward(self.model, self.data)
        self._previous_com = self.data.subtree_com[1].copy()
        self._peak_height = self._initial_height
        self._last_residual_obs = self._observation(np.zeros(3))
        return self._last_residual_obs.copy(), self._diagnostics({"success": False, "failure": False,
            "height": self._height(), "height_gain": 0.0, "vertical_velocity": 0.0})

    def _lowest_body_surface(self):
        # lowest point of each capsule along z
        axis_z = self.data.geom_xmat[self.robot_geoms].reshape(-1, 3, 3)[:, 2, 2]
        size = self.model.geom_size[self.robot_geoms]
        return float(np.min(self.data.geom_xpos[self.robot_geoms, 2] - size[:, 0]
                            - size[:, 1] * np.abs(axis_z)))

    @property
    def _success_height(self):
        if self.active_count and self._lowest_body_surface() < self.traversal_height:
            return np.inf
        return self._initial_height + self.target_height_gain

    def _contacts(self):
        flags = np.zeros(len(self.body_ids))
        obstacle_contacts = 0
        surfaces = set(self._friction_geom_ids) | set(self.bump_ids[:self.active_count])
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            robot = a if a in self.robot_geom_set and b in surfaces else (
                b if b in self.robot_geom_set and a in surfaces else None)
            if robot is not None:
                flags[self.robot_geoms == robot] = 1
                obstacle_contacts += int(a in self.bump_ids or b in self.bump_ids)
        return flags, obstacle_contacts

    def _observation(self, com_velocity):
        rotation = self.data.xmat[1].reshape(3, 3)
        com = self.data.subtree_com[1]
        elapsed = float(self.data.time) - self.controller._time_origin
        cfg = self.controller.gait.config
        phase = -cfg.angular_frequency * max(0, elapsed - self.controller.warmup_duration_s) + cfg.phase_offset
        motion = np.r_[rotation.T @ com_velocity, self.data.qvel[3:6],
                       self._height() - self._initial_height,
                       rotation.T @ np.r_[self.cylinder_xy - com[:2], 0.0],
                       rotation.T @ np.array([0., 0., 1.])]
        geometry = np.zeros((self.slot_count, 10))
        for i, obstacle in enumerate(self.obstacles):
            geometry[i] = np.r_[rotation.T @ (np.asarray(obstacle["center"]) - com),
                                rotation.T @ obstacle["normal"], self.bump_size, 1.0]
        return np.concatenate([
            self.data.qpos[self.qpos_ids], self.data.qvel[self.qvel_ids],
            self.data.actuator_force, self.previous_action,
            [np.sin(phase), np.cos(phase), min(1., elapsed / self.controller.warmup_duration_s)],
            motion, self._contacts()[0], geometry.ravel(),
        ]).astype(np.float32)

    def _diagnostics(self, info):
        info.update(obstacle_count=self.active_count, obstacles=self.obstacles,
                    obstacle_contacts=self._contacts()[1],
                    lowest_body_surface=self._lowest_body_surface(),
                    traversal_height=self.traversal_height if self.active_count else None,
                    residual_mean_abs=float(np.mean(np.abs(self.previous_action))))
        return info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        previous_height = self._previous_height
        previous_action = self.previous_action.copy()
        _, _, terminated, truncated, info = super().step(action)
        height = info["height"]
        dt = self.physics_substeps * self.model.opt.timestep
        com_velocity = (self.data.subtree_com[1] - self._previous_com) / dt
        # dropping too far below the best height also counts as a fall
        self._peak_height = max(self._peak_height, height)
        failure = info["failure"] or height < self._peak_height - self.fall_margin
        success = info["success"] and not failure
        terminated = bool(terminated or failure)
        self._needs_reset = bool(terminated or truncated)
        self.previous_action = action.copy()
        cfg = self.config["reward"]
        parts = {
            "progress": cfg["progress"] * (height - previous_height),
            "slip": -cfg["slip"] * max(0., -info["vertical_velocity"] - cfg["slip_threshold_mps"]) * dt,
            "action_change": -cfg["action_change"] * float(np.mean((action-previous_action)**2)),
            "residual": -cfg["residual"] * float(np.mean(np.abs(action))),
            # action is in [-1, 1], so this is the correction size relative to the max
            "gait_deviation": -self.gait_deviation_penalty * float(np.mean(action ** 2)),
            "effort": -cfg["effort"] * info["mean_abs_torque"] / self.torque_scale,
            "time": -cfg["time"],
            "terminal": cfg["success"] * success - cfg["failure"] * failure,
        }
        # drop the base env's reward fields and report ours
        info = {k: v for k, v in info.items() if not k.startswith("reward_")}
        info.update({f"reward_{k}": v for k, v in parts.items()})
        info.update(success=bool(success), failure=bool(failure))
        if self._state_is_finite():
            self._last_residual_obs = self._observation(com_velocity)
        self._previous_com = self.data.subtree_com[1].copy()
        return self._last_residual_obs.copy(), float(sum(parts.values())), terminated, bool(truncated), self._diagnostics(info)
