# reward function for climbing

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    # reward weights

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
    # progress - torque - parameter changes - time + terminal reward
    config = config or RewardConfig()
    torque_scale = float(torque_scale)
    if not np.isfinite(torque_scale) or torque_scale <= 0.0:
        raise ValueError("torque_scale must be finite and positive")
    if A_step <= 0.0 or phi_step <= 0.0:
        raise ValueError("gait action step sizes must be positive")

    components = {
        "progress": float(config.progress_weight * float(delta_h)),
        "torque": float(
            -config.torque_weight * float(mean_abs_torque) / torque_scale
        ),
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
