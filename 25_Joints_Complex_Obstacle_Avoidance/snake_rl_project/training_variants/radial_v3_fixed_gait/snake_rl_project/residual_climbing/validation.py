"""Fixed-seed validation, best-model scoring and curriculum promotion.

The fixed suite decides the best model. The current-stage suite only decides
when to move to the next stage.
"""
from copy import copy, deepcopy

import numpy as np


def finite_number(value, default=0.):
    """Turn a value into a finite float so the JSON stays valid."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def aggregate(episodes):
    """Average the episode results (success, height, stalls, ...)."""
    if not episodes:
        raise ValueError("Validation requires at least one episode")
    metrics = ("height_gain_m", "max_drawdown_m", "obstacle_stall_s",
               "residual_saturation_fraction", "residual_active_fraction",
               "residual_mean_abs", "residual_no_contact_mean_abs",
               "residual_local_energy_fraction", "steps")
    result = {name: float(np.mean([ep[name] for ep in episodes])) for name in metrics}
    result.update(episodes=len(episodes), successes=sum(bool(ep["success"]) for ep in episodes),
                  success_rate=float(np.mean([ep["success"] for ep in episodes])),
                  failure_rate=float(np.mean([ep["failure"] for ep in episodes])),
                  truncated_rate=float(np.mean([ep["truncated"] for ep in episodes])))
    return result


def checkpoint_score(report):
    """Score for picking the best model; success comes first."""
    fixed, scenarios = report["fixed"], report["scenarios"]
    return [fixed["success_rate"], scenarios["multiple"]["success_rate"], -fixed["failure_rate"],
            fixed["height_gain_m"], -fixed["max_drawdown_m"],
            -fixed["obstacle_stall_s"], -fixed["residual_saturation_fraction"],
            -fixed["residual_mean_abs"]]


def is_better_checkpoint(report, state):
    """Is this better than the best so far? Never accept a drop in smooth/single success."""
    previous = state.get("best_score")
    if previous is None:
        return True
    guard = state.get("best_success_guard", {})
    for scenario in ("smooth", "single"):
        if report["scenarios"][scenario]["success_rate"] < guard.get(scenario, 0.):
            return False
    return tuple(checkpoint_score(report)) > tuple(previous)


def advance_curriculum(state, report, config, num_timesteps):
    """Promote after enough consecutive, distinct current-stage evaluations."""
    result = state.copy()
    curriculum, validation = config["curriculum"], config["validation"]
    stage = state["curriculum_stage"]
    if not curriculum.get("enabled", True) or stage == len(curriculum["stages"]) - 1:
        result["promotion_streak"] = 0
        return result
    old_step = state.get("last_promotion_evaluation_step")
    if old_step is not None and num_timesteps <= old_step:
        return result
    rate = report["current_stage"]["success_rate"]
    eligible = rate >= validation["promotion_success_rate"]
    result["last_promotion_evaluation_step"] = num_timesteps
    result["promotion_streak"] = state.get("promotion_streak", 0) + 1 if eligible else 0
    if result["promotion_streak"] >= validation.get("promotion_patience", 1):
        result.update(curriculum_stage=stage + 1, promotion_streak=0, last_promotion_step=num_timesteps)
    return result


class ValidationRunner:
    """Runs validation episodes in its own env with frozen normalization stats."""

    def __init__(self, config):
        from .local_environment import LocalResidualClimbEnv
        self.config = deepcopy(config)
        self.config["environment"]["max_episode_steps"] = int(
            config["validation"]["max_episode_steps"])
        self.seeds = list(dict.fromkeys(int(seed) for seed in config["validation"]["seeds"]))
        self.promotion_seeds = config["validation"].get("promotion_seeds")
        self.env = LocalResidualClimbEnv(self.config)

    def close(self):
        self.env.close()

    def run(self, model, normalizer, stage):
        # copy the stats so every episode in this run uses the same normalization
        frozen = copy(normalizer)
        frozen.obs_rms = deepcopy(normalizer.obs_rms)
        frozen.training, frozen.norm_reward = False, False
        self.env.set_curriculum_stage(stage)
        fixed = []
        for scenario in ("smooth", "single", "multiple"):
            seeds = self.seeds if scenario == "multiple" else self.seeds[:1]
            fixed.extend(self._episode(model, frozen, scenario, seed) for seed in seeds)
        curriculum = self.config["curriculum"]
        if curriculum.get("enabled", True):
            stage_count = int(curriculum["stages"][stage]["count"])
            seeds = (self.promotion_seeds if self.promotion_seeds is not None else
                     self.seeds if stage_count > 1 else self.seeds[:1])
            current = [self._episode(model, frozen, "curriculum", seed) for seed in seeds]
        else:
            current = [ep for ep in fixed if ep["scenario"] == "multiple"]
        return {"curriculum_stage": int(stage), "fixed": aggregate(fixed),
                "scenarios": {name: aggregate([ep for ep in fixed if ep["scenario"] == name])
                              for name in ("smooth", "single", "multiple")},
                "current_stage": aggregate(current), "fixed_episodes": fixed,
                "current_stage_episodes": current}

    def _episode(self, model, normalizer, scenario, seed):
        obs, initial = self.env.reset(seed=seed, options={"scenario": scenario})
        peak = finite_number(initial.get("height", 0.))
        max_drawdown, max_stall = 0., 0.
        samples = {name: [] for name in (
            "residual_saturation_fraction", "residual_active_fraction", "residual_mean_abs",
            "residual_no_contact_mean_abs", "residual_local_energy_fraction")}
        reward_sum = 0.
        terminated, truncated = False, False
        numerical_failure = False
        for step in range(self.env.max_episode_steps):
            action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)
            numerical_failure |= not np.isfinite(finite_number(reward, np.nan))
            numerical_failure |= not np.isfinite(finite_number(info.get("height", peak), np.nan))
            reward_sum += finite_number(reward)
            height = finite_number(info.get("height", peak), peak)
            peak = max(peak, height)
            max_drawdown = max(max_drawdown, peak - height, finite_number(info.get("max_drawdown_m", 0.)))
            max_stall = max(max_stall, finite_number(info.get("obstacle_stall_s", 0.)))
            fallback = {"residual_saturation_fraction": float(np.mean(np.abs(action) >= .95)),
                        "residual_active_fraction": float(np.mean(np.abs(action) >= .1)),
                        "residual_mean_abs": float(np.mean(np.abs(action)))}
            for name in samples:
                if name == "residual_no_contact_mean_abs" and not info.get("residual_recovery_eligible", True):
                    continue
                samples[name].append(finite_number(info.get(name), fallback.get(name, 0.)))
            if terminated or truncated:
                break
        # running out of validation steps counts as not finishing
        truncated = bool(truncated or not terminated)
        result = {"scenario": scenario, "seed": int(seed), "steps": step + 1,
                  "success": bool(info.get("success", False)) and not numerical_failure,
                  "failure": bool(info.get("failure", False) or numerical_failure), "truncated": truncated,
                  "height_gain_m": finite_number(info.get("height_gain", 0.)),
                  "max_drawdown_m": max_drawdown, "obstacle_stall_s": max_stall,
                  "reward": reward_sum, "obstacles": initial.get("obstacles", [])}
        result.update({name: float(np.mean(values)) if values else 0. for name, values in samples.items()})
        return result
