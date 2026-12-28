"""Base Gym env: MuJoCo physics (part A) + gait controller (part B)."""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from ..b_controller import GaitConfig, ObservationConfig, SnakeControllerInterface
from .reward import RewardConfig, calculate_reward


class SnakeClimbEnv(gym.Env):
    """Snake climbing env. Each step runs one action for one control interval.

    The control interval is rounded to a whole number of physics steps
    (at least one), stored in physics_substeps.
    """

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

        # default scene path, so it works from any working directory
        if scene is None:
            scene = (Path(__file__).resolve().parents[1] / "a_simulator"
                     / "helix_three_band_scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        self.data = mujoco.MjData(self.model)
        self.controller = SnakeControllerInterface(
            gait_config=GaitConfig(num_joints=self.model.nu),
            observation_config=ObservationConfig(num_joints=self.model.nu),
        )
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
            self.model.geom(name).id for name in self._friction_geom_names
        )
        self._friction_profile = {}
        # all actuators in this scene share the same 9 Nm limit
        self.torque_scale = float(np.abs(self.model.actuator_forcerange).max())
        self._elapsed_steps = 0
        self._needs_reset = True
        self._initial_height = None
        self._previous_height = None
        self._episode_max_torque = 0.0
        self._last_observation = None

        # action/observation sizes come from the controller
        self.action_space = spaces.Discrete(self.controller.action_count)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.controller.observation_size,), dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        """Reset the episode. The seed also fixes the random friction."""

        super().reset(seed=seed)
        self._randomize_friction()
        key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "helix_initial"
        )
        if key_id >= 0:
            # start from the saved helix pose on the pole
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
        """Run one control step and return (obs, reward, terminated, truncated, info)."""

        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping this episode")
        # set the new action, then update the joint targets every physics step
        parameters_before = self.controller.parameters
        time_before = float(self.data.time)
        self.controller.apply_action(action)
        torque_samples = []
        for _ in range(self.physics_substeps):
            self.controller.write_control(self.data)
            mujoco.mj_step(self.model, self.data)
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
        if np.isfinite(torque_array).all():
            mean_abs_torque = float(np.mean(np.abs(torque_array)))
            max_abs_torque = float(np.max(np.abs(torque_array)))
        else:
            mean_abs_torque = 0.0
            max_abs_torque = 0.0
            state_is_finite = False
        self._episode_max_torque = max(self._episode_max_torque, max_abs_torque)

        # Keep invalid terminal frames out of the policy's observation history.
        if state_is_finite:
            observation = np.asarray(self.controller.observe(self.model, self.data), dtype=np.float32)
            state_is_finite = np.isfinite(observation).all()
            if state_is_finite:
                self._last_observation = observation.copy()

        success = bool(state_is_finite and height >= self._success_height)
        failure = bool(
            not state_is_finite
            or height <= self._initial_height - self.fall_margin
        )
        terminated = bool(success or failure)
        # hitting the step limit is a truncation, not a failure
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
        return self._last_observation.copy(), reward, terminated, bool(truncated), info

    def render(self):
        """Show the viewer, or return one RGB frame."""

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
        """Pick a random friction for each of the three pole bands."""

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
            # only change sliding friction
            self.model.geom_friction[geom_id, 0] = value
            self._friction_profile[name] = float(value)

    @property
    def _success_height(self):
        """COM height needed to count as a success."""

        if self.target_height is not None:
            return self.target_height
        return self._initial_height + self.target_height_gain

    def _height(self):
        """Height of the snake's center of mass."""

        return float(np.asarray(self.data.subtree_com)[1, 2])

    def _state_is_finite(self):
        """True if the sim state has no NaN/inf."""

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
        """Build the info dict for logging."""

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
        """Close the viewer/renderer if they are open."""

        if self._human_viewer is not None:
            self._human_viewer.close()
            self._human_viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
