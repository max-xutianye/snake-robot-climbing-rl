# G22: DQN, PPO and DQN → BC → PPO

This module contains Xu Tianye's load-aware RL agents. The other contributors'
controllers are in separate directories at the repository root.
No recorded training dataset, replay buffer,
training logs, videos, or plotting scripts are required to run the supplied models.

## 1. Installation

All three modules use the shared Conda environment defined in the parent
directory. It includes Python 3.11, PyTorch 2.14.1, NumPy 2.4.6, MuJoCo 3.5.0
and Gymnasium 1.2.3. Training and validation for these agents run on the CPU.
On Linux x86_64 the environment installs the CPU build of PyTorch.

Start in this folder, which contains `validate.py`. Create the environment
once for the combined project. Package downloads require internet access.

```bash
conda env create -f ../environment.yml
conda activate g22-combined
python validate.py
```

If you have already created `g22-combined`, start with `conda activate g22-combined`.

For graphical viewing, a desktop display and working OpenGL drivers are needed.
On Ubuntu, missing system graphics libraries can be installed with:

```bash
sudo apt-get install libgl1 libglfw3
```

Do not set `MUJOCO_GL=egl` for the interactive viewer. Numerical validation without
`--render` does not open a window. On headless servers, use numerical validation.

## 2. Validate a trained model once

```bash
python validate.py --agent dqn_bc_ppo
python validate.py --agent dqn
python validate.py --agent ppo
```

Each command runs one complete deterministic episode and prints success, height
gain, completion time and torque statistics. These are demonstrations, not estimates
of general success rate. Different policies have different saved tasks: DQN/PPO use
the constant-radius friction column; DQN→BC→PPO uses the randomized transition column.
Do not interpret their single-episode returns as a controlled comparison.

To see the final policy in MuJoCo:

```bash
python validate.py --agent dqn_bc_ppo --render --delay 0.01
```

The window closes when the episode finishes. Close the window or press Ctrl+C in
the terminal to interrupt. `--delay` controls playback pacing, not physics.
Use `--checkpoint PATH` and `--seed NUMBER` to test other checkpoints/scenes.
Load only trusted checkpoint files.

Packaging checks (18 November 2026): all three supplied checkpoints completed a
successful episode with seed 8000000 from this standalone folder. DQN and PPO
optimizer-update smoke tests, fresh demonstration collection, BC training, and
BC-to-randomized-PPO fine-tuning completed. Off-screen MuJoCo rendering produced
a valid RGB frame. These checks used the module's original environment.
See the [combined README](../README.md) for the shared environment and its
validation instructions. The short training runs checked that the code executed.

## 3. Main files

| Path | Purpose |
|---|---|
| `validate.py` | One-episode numerical or interactive demonstration |
| `models/dqn_torque.pt` | Trained torque-aware DQN, seed 42 |
| `models/ppo_torque.pt` | Trained torque-aware PPO, seed 42 |
| `models/dqn_bc_ppo.pt` | DQN demonstration initialization followed by 100,000 randomized PPO steps, seed 43 |
| `snake_rl_project/learning_agent/dqn/` | Q-network learning, replay, target network, training and evaluation |
| `snake_rl_project/learning_agent/ppo/` | PPO updates, rollout collection, training and evaluation |
| `snake_rl_project/learning_agent/imitation/collect.py` | Generate demonstrations from a DQN policy |
| `snake_rl_project/learning_agent/imitation/train_bc.py` | Fit the actor to demonstration actions; initialize the critic to zero |
| `snake_rl_project/learning_agent/imitation/generalization.py` | Variable-radius/friction test environment |
| `snake_rl_project/learning_agent/common/` | Rewards/task settings, randomization, geometry and shared evaluation |
| `snake_rl_project/neural_network/` | MLP networks and observation scaling |
| `snake_rl_project/a_simulator/` | Required robot XML and three STL assets |
| `snake_rl_project/b_controller/` | Analytical gait, observation builder and controller interface |
| `snake_rl_project/c_environment/` | Required Gymnasium simulation and base reward |

The input contains 237 values; nine actions adjust gait amplitude and phase.
The shared MLP has widths 256 and 128. The additional squared-torque reward weight
is a soft penalty, not a change to the physical 9 Nm actuator limit.
Models preserve preprocessing and task settings. `model_manifest.json` records
their original run identifiers and hashes; no original filesystem path is needed.

## 4. Complete training workflow

All commands below run from this folder. Output directories must be new; use new
names when repeating an experiment. Online data are generated in MuJoCo, not read
from a supplied dataset. Training is stochastic and not guaranteed to reproduce
the exact submitted weights or succeed on every scene.

### DQN: base policy, then torque-aware fine-tuning

```bash
python -m snake_rl_project.learning_agent.dqn.train --total-timesteps 100000 --seed 42 --output outputs/dqn_base
python -m snake_rl_project.learning_agent.dqn.train --finetune outputs/dqn_base/final.pt --total-timesteps 100000 --reward-mode torque_high --seed 42 --output outputs/dqn_torque
```

DQN counts **new** interactions in each run. Fine-tuning starts a fresh replay
buffer under the new reward; source training cost is additional.

### PPO: base policy, then torque-aware fine-tuning

```bash
python -m snake_rl_project.learning_agent.ppo.train --total-timesteps 100000 --seed 42 --output outputs/ppo_base
python -m snake_rl_project.learning_agent.ppo.train --finetune outputs/ppo_base/final.pt --total-timesteps 200000 --reward-mode torque_high --ramp-steps 50000 --seed 42 --output outputs/ppo_torque
```

PPO `--total-timesteps` is the **target cumulative counter**, so the second command
adds 100,000 interactions. `--resume CHECKPOINT` restores optimizer/settings but
starts a new simulator episode; it is not bitwise replay of an interrupted episode.

### DQN → BC → randomized PPO

Use the supplied trained DQN, or replace its path with your newly trained DQN:

```bash
python -m snake_rl_project.learning_agent.imitation.collect --checkpoint models/dqn_torque.pt --episodes 40 --seed 4000000 --output outputs/demos
python -m snake_rl_project.learning_agent.imitation.train_bc --data outputs/demos/demonstrations.pt --epochs 20 --seed 42 --output outputs/bc
python -m snake_rl_project.learning_agent.ppo.train --finetune outputs/bc/bc_init.pt --scene transition_randomized --reward-mode torque_low --total-timesteps 100000 --seed 43 --output outputs/dqn_bc_ppo
python validate.py --agent dqn_bc_ppo --checkpoint outputs/dqn_bc_ppo/final.pt
```

BC splits **whole successful trajectories**, not adjacent frames, into training
and validation. At least two distinct successful trajectories are required. The
actor/shared layers are learned from actions; the critic starts at zero. PPO then
interacts with randomized radius changes (5–15 mm) and friction (0.6–1.0), with
torque penalty weight 0.1 instead of the DQN teacher's 0.4. The motor limit remains
9 Nm. DQN training and BC preparation costs are separate from PPO online steps.
Saved models are functional experimental policies, not claims of global convergence.

### Multiple-episode numerical testing

```bash
python -m snake_rl_project.learning_agent.dqn.evaluate --checkpoint models/dqn_torque.pt --episodes 10 --seed 5000000 --output outputs/dqn_test.json
python -m snake_rl_project.learning_agent.ppo.evaluate --checkpoint models/dqn_bc_ppo.pt --episodes 10 --seed 8000000 --output outputs/transfer_test.json
```

## 5. Load metrics

Validation reports high-load fractions at 80% and 90% of the actuator limit
(7.2 and 8.1 Nm). Fractions average across all joints and physics samples, not
the time during which any one joint is overloaded. High-load seconds are the
mean duration per joint. Episode metrics are computed first, then averaged over
cases, including failures. Integrated torque magnitude sums all joints over
time (Nm s); it is not electrical energy. The main report uses 80%; 90% is a
post-hoc sensitivity check. These metrics do not establish motor damage,
temperature or battery endurance. The peak limit stays at 9 Nm.

For the supplied seed43 model, the 24-case reference high-load fractions are
26.3715% (fixed) versus 18.5350% (learned) at 80%, and 20.7501% versus
14.7637% at 90%, with 24/24 successes for both. This is a specific model
comparison, not evidence that every training seed or every fixed gait is worse.
Additional diagnostics do not change reward, observations or model weights.

## 6. Integration and attribution

Keep the `snake_rl_project` package and asset-relative paths intact when combining
this folder with the other members' code. Resolve shared A/B/C files together;
do not overwrite different teammate versions blindly. The original experiment
archive remains outside this submission folder.

PyTorch supplies tensor operations, neural-network layers and optimization;
Gymnasium supplies the environment interface; MuJoCo supplies dynamics/contact
simulation and visualization; NumPy supplies numerical processing. PPO, DQN and
behavior cloning are established algorithms, not claimed as new algorithms here.
This submission contains project-specific implementations, not a Stable-Baselines3
training wrapper. A/C simulation assets and the transition-column geometry are
shared group dependencies. See the repository's [attribution record](../ATTRIBUTION.md)
for robot geometry provenance, permission status and licensing. Code comments
alone do not establish ownership or an external-code percentage.

AI assistance was used in code development, debugging, experiment tooling,
packaging and documentation. The final report should identify the actual tools
used and accurately describe their scope; group members remain responsible for
verifying the code and submitted claims. This folder does not include the other
members' separate teacher–student implementations.
