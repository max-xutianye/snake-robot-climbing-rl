"""Train the local residual A2C teacher with validation and a bump-height curriculum."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from .config import load_config
from .validation import ValidationRunner, advance_curriculum, checkpoint_score, is_better_checkpoint

PROFILE = "local_residual_v2"


def train(config, output_dir, resume=None):
    import torch
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from agents.teacher_a2c import save_checkpoint
    from experiments.config import save_json
    from .local_environment import LocalResidualClimbEnv
    from .local_policy import LocalResidualPolicy

    cfg, validation_cfg = config["training"], config["validation"]
    torch.set_num_threads(cfg["threads"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "monitor").mkdir()

    def factory(rank):
        def build():
            return Monitor(LocalResidualClimbEnv(config), str(out / "monitor" / str(rank)),
                           info_keywords=("curriculum_stage", "obstacle_exposed_height_m"))
        return build

    factories = [factory(rank) for rank in range(cfg["n_envs"])]
    vector = (SubprocVecEnv(factories, start_method="spawn") if cfg["vectorization"] == "subprocess"
              else DummyVecEnv(factories))
    env, validator = None, None
    try:
        options = dict(device=cfg["device"], learning_rate=cfg["learning_rate"], n_steps=cfg["n_steps"],
                       gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"], ent_coef=cfg["ent_coef"],
                       max_grad_norm=cfg.get("max_grad_norm", .5),
                       normalize_advantage=cfg.get("normalize_advantage", True),
                       rms_prop_eps=cfg.get("rms_prop_eps", 1e-5))
        if resume:
            env = VecNormalize.load(str(Path(resume) / "vecnormalize.pkl"), vector)
            env.training = True
            model = A2C.load(Path(resume) / "model.zip", env=env, **options)
            env.gamma = cfg["gamma"]
            # the loaded optimizer may still have the old epsilon
            for group in model.policy.optimizer.param_groups:
                if "eps" in group:
                    group["eps"] = cfg.get("rms_prop_eps", 1e-5)
        else:
            env = VecNormalize(vector, norm_obs=True, norm_reward=True, clip_obs=10., gamma=cfg["gamma"])
            model = A2C(LocalResidualPolicy, env, seed=cfg["seed"], **options,
                        policy_kwargs={"net_arch": dict(pi=cfg["hidden_layers"], vf=cfg["hidden_layers"]),
                                       "activation_fn": torch.nn.ReLU,
                                       "log_std_init": cfg["initial_log_std"]}, verbose=1)
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
        env.seed(cfg["seed"])
        if resume:
            state = json.loads((Path(resume) / "metadata.json").read_text())["training_state"]
        else:
            state = {"curriculum_stage": 0, "promotion_streak": 0, "last_promotion_step": 0,
                     "last_promotion_evaluation_step": None}
        state.update(best_score=None, best_success_guard={}, best_checkpoint=None)
        stages = config["curriculum"]["stages"]
        env.env_method("set_curriculum_stage", state["curriculum_stage"])
        metadata = {"profile": PROFILE, "algorithm": "SB3 A2C bounded local joint residual",
                    "config": config,
                    "observation_groups": env.get_attr("observation_groups")[0],
                    "body_diameter_m": env.get_attr("body_diameter")[0],
                    "resumed_from": str(resume) if resume else None,
                    "training_state": state}
        save_json(out / "metadata.json", metadata)
        model.set_logger(configure(str(out), ["stdout", "csv"]))
        if validation_cfg.get("enabled", True):
            validator = ValidationRunner(config)

        class Checkpoints(BaseCallback):
            def __init__(self):
                super().__init__()
                self.next_save = model.num_timesteps + cfg["checkpoint_freq"]
                self.next_eval = model.num_timesteps + validation_cfg["eval_freq"]
                self.last_validation_update = None
                self.last_validation = None

            def apply_stage(self, reason):
                stage = state["curriculum_stage"]
                env.env_method("set_curriculum_stage", stage)
                height = min(stages[stage]["height_body_diameters"], config["obstacles"]["height_body_diameters"])
                entry = {"num_timesteps": int(model.num_timesteps), "stage": stage, "height_body_diameters": height,
                         "reason": reason, "mode": "success", "enabled": config["curriculum"].get("enabled", True)}
                with (out / "curriculum.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
                self.logger.record("curriculum/stage", stage)
                self.logger.record("curriculum/height_body_diameters", height)
                print(f"Curriculum step={model.num_timesteps}: stage={stage}, "
                      f"height={height:.1f}D (applies on reset)", flush=True)

            def save(self, directory, report=None):
                metadata["training_state"] = deepcopy(state)
                save_checkpoint(directory, model, env, metadata, validation=report)
                save_json(out / "metadata.json", metadata)

            def validate(self, reason):
                if validator is None:
                    return
                update = int(model._n_updates)
                if self.last_validation_update == update:
                    return
                report = validator.run(model, env, state["curriculum_stage"])
                selected = is_better_checkpoint(report, state)
                prior_stage = state["curriculum_stage"]
                promoted = advance_curriculum(state, report, config, model.num_timesteps)
                state.update(promoted)
                if state["curriculum_stage"] != prior_stage:
                    self.apply_stage("success")
                if selected:
                    state["best_score"] = checkpoint_score(report)
                    state["best_success_guard"] = {
                        name: report["scenarios"][name]["success_rate"] for name in ("smooth", "single")}
                    state["best_checkpoint"] = "best"
                report.update(num_timesteps=int(model.num_timesteps), policy_updates=update,
                              reason=reason, selected_best=selected,
                              promoted=state["curriculum_stage"] != prior_stage,
                              training_state=deepcopy(state))
                with (out / "validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(report, allow_nan=False) + "\n")
                self.last_validation, self.last_validation_update = report, update
                for name, metrics in report["scenarios"].items():
                    self.logger.record(f"validation/{name}_success", metrics["success_rate"])
                self.logger.record("validation/current_stage_success", report["current_stage"]["success_rate"])
                self.logger.record("validation/current_stage_successes", report["current_stage"]["successes"])
                self.logger.record("validation/current_stage_episodes", report["current_stage"]["episodes"])
                self.logger.record("validation/saturation_fraction", report["fixed"]["residual_saturation_fraction"])
                self.logger.record("curriculum/stage", state["curriculum_stage"])
                print(f"Validation step={model.num_timesteps} update={update}: "
                      f"current={report['current_stage']['successes']}/{report['current_stage']['episodes']} "
                      f"({report['current_stage']['success_rate']:.3f}), "
                      f"fixed_success={report['fixed']['success_rate']:.3f}, "
                      f"stage={prior_stage}->{state['curriculum_stage']}, best={selected}", flush=True)
                if selected:
                    self.save(out / "best", report)
                else:
                    metadata["training_state"] = deepcopy(state)
                    save_json(out / "metadata.json", metadata)

            def _on_training_start(self):
                self.apply_stage("initial")
                self.validate("initial")
                self.save(out / "initial", self.last_validation)

            def _on_rollout_start(self):
                # runs right after each A2C update, so we validate the updated policy
                if self.num_timesteps >= self.next_eval:
                    self.validate("periodic")
                    self.next_eval = self.num_timesteps + validation_cfg["eval_freq"]
                if self.num_timesteps >= self.next_save:
                    self.save(out / f"step_{self.num_timesteps}", self.last_validation)
                    self.next_save = self.num_timesteps + cfg["checkpoint_freq"]

            def _on_step(self):
                for info in self.locals["infos"]:
                    if "episode" in info:
                        self.logger.record("task/success", float(info.get("success", False)))
                        for key in ("height_gain", "obstacle_count", "residual_mean_abs",
                                    "residual_saturation_fraction", "max_drawdown_m", "obstacle_stall_s",
                                    "obstacle_exposed_height_m", "curriculum_stage"):
                            if info.get(key) is not None:
                                self.logger.record(f"task/{key}", info[key])
                return True

            def _on_training_end(self):
                self.validate("final")

        callback = Checkpoints()
        started, start_steps = time.perf_counter(), model.num_timesteps
        interrupted = False
        try:
            model.learn(total_timesteps=cfg["total_timesteps"], callback=callback,
                        reset_num_timesteps=not bool(resume), log_interval=10)
        except KeyboardInterrupt:
            interrupted = True
        # training can be stopped mid-validation; always save the latest model
        callback.save(out / ("interrupted" if interrupted else "final"), callback.last_validation)
        save_json(out / "run_summary.json", {
            "timesteps": model.num_timesteps, "new_timesteps": model.num_timesteps - start_steps,
            "policy_updates": int(model._n_updates), "seconds": time.perf_counter() - started,
            "interrupted": interrupted,
            "finite_parameters": all(bool(torch.isfinite(p).all()) for p in model.policy.parameters()),
            "mean_action_head_weight_abs": float(model.policy.action_net.weight.abs().mean().detach()),
            "training_state": state,
            "note": "Best selection uses held-out task success, not shaped return. Short-horizon smoke "
                    "validation establishes execution only; use full paired evaluation for competence.",
        })
    finally:
        if validator is not None:
            validator.close()
        (env if env is not None else vector).close()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML overlay on local defaults, or on saved config when resuming")
    parser.add_argument("--output-dir", default="checkpoints/residual_local_radial_v3")
    parser.add_argument("--resume", help="Local-v2 checkpoint directory; old residual models require retraining")
    parser.add_argument("--total-timesteps", type=int, help="Additional transitions when resuming")
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--vectorization", choices=["dummy", "subprocess"])
    parser.add_argument("--eval-freq", type=int)
    parser.add_argument("--eval-max-steps", type=int)
    args = parser.parse_args()
    base = (json.loads((Path(args.resume) / "metadata.json").read_text())["config"]
            if args.resume else None)
    config = load_config(args.config, base=base)
    for name in ("total_timesteps", "n_envs", "device", "vectorization"):
        if getattr(args, name) is not None:
            config["training"][name] = getattr(args, name)
    if args.eval_freq is not None:
        config["validation"]["eval_freq"] = args.eval_freq
    if args.eval_max_steps is not None:
        config["validation"]["max_episode_steps"] = args.eval_max_steps
    print(train(config, args.output_dir, args.resume))


if __name__ == "__main__":
    main()
