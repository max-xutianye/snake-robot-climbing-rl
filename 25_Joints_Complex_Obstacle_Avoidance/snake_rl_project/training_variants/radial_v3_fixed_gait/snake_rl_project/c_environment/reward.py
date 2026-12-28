"""Reward function for the climbing environment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights."""

    progress_weight: float = 10.0
    torque_weight: float = 0.01
    action_change_weight: float = 0.005
    time_penalty: float = 0.001
    success_bonus: float = 5.0
    failure_penalty: float = 5.0


def calculate_reward(
    *,
    delta_h,
    mean_abs_torque,
    torque_scale,
    delta_A,
    delta_phi,
    A_step,
    phi_step,
    success=False,
    failure=False,
    config=None,
):
    """Compute the total reward and return it together with each part.

    progress: reward for going up
    torque: penalty on motor effort (divided by the torque limit)
    action_change: penalty for changing A/phi (in units of one action step)
    time: small penalty every step
    terminal: bonus on success, penalty on failure
    """
    config = config or RewardConfig()
    torque_scale = float(torque_scale)
    components = {
        "progress": float(config.progress_weight * float(delta_h)),
        "torque": float(-config.torque_weight * float(mean_abs_torque) / torque_scale),
        "action_change": float(
            -config.action_change_weight
            * (abs(float(delta_A)) / A_step + abs(float(delta_phi)) / phi_step)
        ),
        "time": float(-config.time_penalty),
        "terminal": float(
            config.success_bonus * bool(success)
            - config.failure_penalty * bool(failure)
        ),
    }
    return float(sum(components.values())), components
