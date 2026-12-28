# gym environment: connect mujoco simulator, controller, reward and episode logic

from numbers import Integral
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from ..b_controller import SnakeControllerInterface
from .reward import RewardConfig, calculate_reward


class SnakeClimbEnv(gym.Env):
    # gym environment for snake climbing

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 20,
    }

    def __init__(
        self,
        scene=None,
        control_interval=0.05,
        max_episode_steps=1000,
        target_height=None,
        target_height_gain=0.25,
        fall_margin=0.10,
        reward_config=None,
        friction_min=0.2,
        friction_max=0.9,
        render_mode=None,
        render_width=640,
        render_height=480,
    ):
        super().__init__()
        control_interval = float(control_interval)
        if not np.isfinite(control_interval) or control_interval <= 0:
            raise ValueError("control_interval must be finite and positive")
        if (isinstance(max_episode_steps, (bool, np.bool_))
                or not isinstance(max_episode_steps, Integral)
                or max_episode_steps <= 0):
            raise ValueError("max_episode_steps must be a positive integer")
        if target_height is not None and not np.isfinite(target_height):
            raise ValueError("target_height must be finite when provided")
        if not np.isfinite(target_height_gain) or target_height_gain <= 0:
            raise ValueError("target_height_gain must be finite and positive")
        if not np.isfinite(fall_margin) or fall_margin <= 0:
            raise ValueError("fall_margin must be finite and positive")
        if (not np.isfinite(friction_min) or not np.isfinite(friction_max)
                or friction_min < 0.0 or friction_min > friction_max):
            raise ValueError(
                "friction bounds must be finite and satisfy 0 <= min <= max"
            )
        if render_mode not in self.metadata["render_modes"] + [None]:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")
        for name, value in (
            ("render_width", render_width), ("render_height", render_height)
        ):
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Integral) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")

        # load mujoco scene
        if scene is None:
            scene = (Path(__file__).resolve().parents[1] / "a_simulator"
                     / "helix_three_band_scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        self.data = mujoco.MjData(self.model)
        self.controller = SnakeControllerInterface()
        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = max(1, int(round(1.0 / control_interval)))
        self._human_viewer = None
        self._renderer = None
        self.control_interval = control_interval
        self.physics_substeps = max(
            1, int(round(control_interval / self.model.opt.timestep))
        )
        self.max_episode_steps = int(max_episode_steps)
        self.target_height = (
            None if target_height is None else float(target_height)
        )
        self.target_height_gain = float(target_height_gain)
        self.fall_margin = float(fall_margin)
        self.reward_config = reward_config or RewardConfig()
        self.friction_min = float(friction_min)
        self.friction_max = float(friction_max)
        self._friction_geom_names = (
            "cylinder_band_1", "cylinder_band_2", "cylinder_band_3"
        )
        self._friction_geom_ids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in self._friction_geom_names
        )
        if any(geom_id < 0 for geom_id in self._friction_geom_ids):
            raise ValueError(
                "scene must define cylinder_band_1, cylinder_band_2, "
                "and cylinder_band_3 for friction randomization"
            )
        self._friction_profile = {}
        force_ranges = np.asarray(self.model.actuator_forcerange, dtype=np.float64)
        finite_limits = np.max(np.abs(force_ranges), axis=1)
        finite_limits = finite_limits[np.isfinite(finite_limits) & (finite_limits > 0)]
        # actuator force limit used to normalize torque penalty
        self.torque_scale = float(np.mean(finite_limits)) if finite_limits.size else 1.0
        self._elapsed_steps = 0
        self._needs_reset = True
        self._initial_height = None
        self._previous_height = None
        self._episode_max_torque = 0.0
        self._last_observation = None

        # action and observation size come from controller
        self.action_space = spaces.Discrete(self.controller.action_count)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.controller.observation_size,), dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        # reset simulator, friction and controller

        super().reset(seed=seed)
        self._randomize_friction()
        key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "helix_initial"
        )
        if key_id >= 0:
            # start from the fitted helix pose
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset(self.data)
        self._elapsed_steps = 0
        self._initial_height = self._height()
        self._previous_height = self._initial_height
        self._episode_max_torque = 0.0
        self._needs_reset = False
        observation = np.asarray(
            self.controller.observe(self.model, self.data), dtype=np.float32
        )
        self._last_observation = observation.copy()
        info = self._info(
            height=self._initial_height,
            vertical_velocity=0.0,
            mean_abs_torque=0.0,
            max_abs_torque=0.0,
            success=False,
            failure=False,
            reward_components=None,
        )
        if self.render_mode == "human":
            self.render()
        return observation, info

    def step(self, action):
        # apply one high-level action and run mujoco for one control interval

        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping this episode")
        # action changes A and phi; controller writes joint targets
        parameters_before = self.controller.parameters
        time_before = float(self.data.time)
        self.controller.apply_action(action)
        torque_samples = []
        for _ in range(self.physics_substeps):
            self.controller.write_control(self.data)
            mujoco.mj_step(self.model, self.data)
            self._after_physics_step()
            torque_samples.append(np.asarray(self.data.actuator_force).copy())

        self._elapsed_steps += 1
        state_is_finite = self._state_is_finite()
        height = self._height() if state_is_finite else self._previous_height
        elapsed_time = float(self.data.time) - time_before
        vertical_velocity = (
            (height - self._previous_height) / elapsed_time
            if state_is_finite and elapsed_time > 0.0 else 0.0
        )
        torque_array = np.asarray(torque_samples, dtype=np.float64)
        torque_is_finite = torque_array.size > 0 and np.isfinite(torque_array).all()
        if torque_is_finite:
            mean_abs_torque = float(np.mean(np.abs(torque_array)))
            max_abs_torque = float(np.max(np.abs(torque_array)))
        else:
            mean_abs_torque = 0.0
            max_abs_torque = 0.0
        state_is_finite = state_is_finite and torque_is_finite
        self._episode_max_torque = max(self._episode_max_torque, max_abs_torque)

        success = bool(state_is_finite and self._is_success(height))
        failure = bool(
            not state_is_finite
            or height <= self._initial_height - self.fall_margin
        )
        terminated = bool(success or failure)
        # success/failure terminate; time limit truncates
        truncated = self._elapsed_steps >= self.max_episode_steps
        self._needs_reset = terminated or truncated

        parameters_after = self.controller.parameters
        reward, components = calculate_reward(
            delta_h=height - self._previous_height,
            mean_abs_torque=mean_abs_torque,
            torque_scale=self.torque_scale,
            delta_A=parameters_after["amplitude"] - parameters_before["amplitude"],
            delta_phi=(parameters_after["phase_difference"]
                       - parameters_before["phase_difference"]),
            A_step=self.controller.gait.config.A_step,
            phi_step=self.controller.gait.config.phi_step,
            success=success,
            failure=failure,
            config=self.reward_config,
        )

        # update the 3-frame observation once per gym step
        if state_is_finite:
            observation = np.asarray(
                self.controller.observe(self.model, self.data), dtype=np.float32
            )
            if np.isfinite(observation).all():
                self._last_observation = observation.copy()
            else:
                observation = self._last_observation.copy()
                if not failure:
                    success = False
                    failure = True
                    terminated = True
                    self._needs_reset = True
                    components["terminal"] = -self.reward_config.failure_penalty
                    reward = float(sum(components.values()))
        else:
            observation = self._last_observation.copy()

        self._previous_height = height
        info = self._info(
            height=height,
            vertical_velocity=vertical_velocity,
            mean_abs_torque=mean_abs_torque,
            max_abs_torque=max_abs_torque,
            success=success,
            failure=failure,
            reward_components=components,
        )
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, bool(truncated), info

    def _after_physics_step(self):
        # Training variants can track contacts at the physics timestep.
        pass

    def _is_success(self, height):
        return height >= self._success_height

    def render(self):
        # human viewer or rgb frame

        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            if self._human_viewer is None:
                from mujoco import viewer

                self._human_viewer = viewer.launch_passive(self.model, self.data)
            if self._human_viewer.is_running():
                self._human_viewer.sync()
            return None

        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.render_height,
                width=self.render_width,
            )
        self._renderer.update_scene(self.data)
        return np.asarray(self._renderer.render(), dtype=np.uint8)

    def _randomize_friction(self):
        # randomize sliding friction for each cylinder band

        sliding_friction = self.np_random.uniform(
            self.friction_min,
            self.friction_max,
            size=len(self._friction_geom_ids),
        )
        for name, geom_id, value in zip(
            self._friction_geom_names,
            self._friction_geom_ids,
            sliding_friction,
        ):
            # keep torsional and rolling friction unchanged
            self.model.geom_friction[geom_id, 0] = value
            self._friction_profile[name] = float(value)

    @property
    def _success_height(self):
        # target COM height for success

        if self.target_height is not None:
            return self.target_height
        return self._initial_height + self.target_height_gain

    def _height(self):
        # snake COM height

        return float(np.asarray(self.data.subtree_com)[1, 2])

    def _state_is_finite(self):
        # check for numerical failure

        values = (
            self.data.qpos,
            self.data.qvel,
            self.data.ctrl,
            self.data.actuator_force,
            self.data.subtree_com,
        )
        return bool(np.isfinite(self.data.time) and all(
            np.isfinite(np.asarray(value)).all() for value in values
        ))

    def _info(
        self,
        *,
        height,
        vertical_velocity,
        mean_abs_torque,
        max_abs_torque,
        success,
        failure,
        reward_components,
    ):
        # values used for debugging and evaluation

        parameters = self.controller.parameters
        info = {
            "height": float(height),
            "height_gain": float(height - self._initial_height),
            "vertical_velocity": float(vertical_velocity),
            "A": float(parameters["amplitude"]),
            "phi": float(parameters["phase_difference"]),
            "mean_abs_torque": float(mean_abs_torque),
            "max_abs_torque": float(max_abs_torque),
            "episode_max_torque": float(self._episode_max_torque),
            "success": bool(success),
            "failure": bool(failure),
            "episode_step": int(self._elapsed_steps),
            "friction_profile": dict(self._friction_profile),
        }
        if reward_components is not None:
            info.update({
                f"reward_{name}": float(value)
                for name, value in reward_components.items()
            })
        return info

    def close(self):
        # close mujoco rendering resources

        if self._human_viewer is not None:
            self._human_viewer.close()
            self._human_viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
