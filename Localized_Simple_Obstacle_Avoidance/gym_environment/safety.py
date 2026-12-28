"""Unchanged nominal + residual, joint clamp, then rate-limit order."""
import numpy as np
JOINT_COUNT=25
def _vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (JOINT_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain 25 finite values")
    return result

def execute_scaled_residual_command(scaled_residual, nominal_target, previous_command,
                                    joint_low, joint_high, command_rate_limit_rad=.10):
    """Apply a residual already computed once for the current outer interval."""
    scaled = _vector(scaled_residual, "scaled residual")
    nominal = _vector(nominal_target, "nominal target")
    previous = _vector(previous_command, "previous command")
    low = _vector(joint_low, "joint low"); high = _vector(joint_high, "joint high")
    if np.any(low >= high) or not np.isfinite(command_rate_limit_rad) or command_rate_limit_rad <= 0:
        raise ValueError("invalid residual safety limits")
    proposed = nominal + scaled
    joint_clamped = np.clip(proposed, low, high)
    command_change = joint_clamped - previous
    limited_change = np.clip(command_change, -float(command_rate_limit_rad), float(command_rate_limit_rad))
    executed = np.clip(previous + limited_change, low, high)
    return {"q_nominal": nominal.copy(), "scaled_residual": scaled.copy(),
        "proposed_target": proposed.copy(),
        "joint_limit_clamped_target": joint_clamped.copy(),
        "executed_rate_limited_target": executed.copy(),
        "joint_limit_clamped": bool(np.any(np.abs(joint_clamped - proposed) > 1e-12)),
        "target_rate_limited": bool(np.any(np.abs(limited_change - command_change) > 1e-12)),
        "finite_command": bool(np.isfinite(executed).all())}
