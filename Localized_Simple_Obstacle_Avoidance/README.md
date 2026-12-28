# Localized Simple Obstacle Avoidance

Zhang Qingyi — ME5418 Group 22.

A residual SAC actor adds corrections to nine joints of a rolling-helix gait.
C1 combines the actor with a hand-designed causal gain scheduler; F1 is the fixed
gait used for comparison. The actor uses a 20 × 99 history and a 64-value latent
vector. Raw corrections are bounded by ±0.03 rad. C1 applies gain 0.5–0.75 before
joint and command-rate limiting.

## Demonstration

Install the [shared environment](../README.md), then run from the submission root:

```bash
conda activate g22-combined
cd Localized_Simple_Obstacle_Avoidance
python -m demo.compare
```

All remaining commands run from this module directory. The default compares F1
and C1 on the 20 mm development scene using `checkpoints/actor_0005000.pt`.

```bash
python -m demo.compare --controller c1 --render
python -m demo.compare --scenario video20
python -m demo.compare --scenario video80
```

The viewer requires a desktop and OpenGL. The last two commands replay the video
scenarios; they do not create a new video or an independent test set.

## Train, save and resume

The training entry point starts from the provided pretrained BC model and its
frozen normalizer. It copies the encoder and selected output rows, resets the SAC
log-standard-deviation to `log(0.03)`, and creates fresh critics, optimizers and
replay. The actor remains trainable. BC training is not included; the online SAC
run needs no external offline dataset. This entry point does not exactly recreate
the historical training run used for the supplied demonstration actor.

```bash
python -m learning_agent.train --init-bc checkpoints/joint_bc_inference.pt --steps 1100 --seed 9721 --output ../../g22_localized_runs/bc_1100
```

This short run makes 101 updates after the 1,000-decision learning threshold.
Increase `--steps` for longer training. Outputs include episode metrics,
`completion.json`, and `learner_0001100.pt`. Use a new output directory for each run.
Omitting all start flags uses the bundled BC model.

To resume the saved learner:

```bash
python -m learning_agent.train --resume ../../g22_localized_runs/bc_1100/learner_0001100.pt --steps 1120 --output ../../g22_localized_runs/resumed_1120
```

`--steps` includes decisions already completed. Resume restores the learner,
replay and random states, then starts a new physical episode. For actor-only
continuation, use `--init-checkpoint PATH` instead of `--init-bc PATH`; critics,
optimizers and replay then start fresh. The three start flags are mutually exclusive.

## Evaluate a saved model

```bash
python -m demo.validate --checkpoint ../../g22_localized_runs/bc_1100/learner_0001100.pt
python -m demo.compare --controller c1 --checkpoint ../../g22_localized_runs/bc_1100/learner_0001100.pt
python -m demo.validate --checkpoint ../../g22_localized_runs/resumed_1120/learner_0001120.pt
```

The C1 command reuses the frozen detector. Results identify the loaded checkpoint,
success, physical validity, time, mechanical work and high-torque exposure. A
missing or incompatible checkpoint produces an error. Exit codes are 0 for valid
success, 1 for a completed episode without valid success, and 2 for a runtime error.

Ordinary validation uses nominal F0, gain 1, and a 1.3 m rise within 60 s. The F1/C1
comparison also checks whole-body obstacle passage and support recovery, with its
own physical-validity checks. A short training run checks the workflow, not
convergence or generalization.

## Main files

| File/directory | Purpose |
| --- | --- |
| `gym_environment/` | Simulator, observations, gait, reward, scheduler and command limits |
| `neural_network/networks.py` | Actor, critics, normalization and BC initialization |
| `learning_agent/` | Online SAC training, replay and checkpoint save/resume |
| `demo/` | Validation, viewers and F1/C1 examples |
| `checkpoints/actor_0005000.pt` | Supplied trained demonstration actor |
| `checkpoints/joint_bc_inference.pt` | Provided BC initialization and normalizer |

The active joints are 6–9 and 17–21, zero based. Other joints receive zero residual.
Mechanical work sums absolute joint power; high-torque exposure sums time above
8.1 Nm across joints, in joint-seconds. These are mechanical measures, not battery
energy measurements.

Source and asset credits are in [CODE_ATTRIBUTION.md](CODE_ATTRIBUTION.md), with
framework notices in `LICENSE_NOTICES/`. Keep training outputs outside the
submission and retain the supplied demonstration model.
