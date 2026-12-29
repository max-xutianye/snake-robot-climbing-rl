# Snake Robot Climbing with Reinforcement Learning

**Load-aware climbing · Stable obstacle traversal · Complex obstacle traversal**

Three complementary controllers for a simulated snake robot climbing columns in
MuJoCo. The project studies two practical challenges: limiting actuator load while
maintaining upward progress, and negotiating changes in column geometry and
obstacles. Developed by ME5418 Group 22 at the National University of Singapore.

[Demo video](Group_Demo_Video.mp4) · [Quick start](#quick-start) ·
[Methods](#three-control-modules) · [Results](#selected-results) ·
[Team](#team) · [Training data](https://github.com/max-xutianye/snake-robot-climbing-rl/releases/tag/v1.0.0) · [Sources](ATTRIBUTION.md)

## Demonstration

The [group demonstration video](Group_Demo_Video.mp4) presents all three modules.
Download the MP4 if your GitHub view does not offer inline playback. This is a
simulation project, not a hardware validation study.

## Three control modules

| Module | Approach | Focus |
| --- | --- | --- |
| [High-torque exposure reduction](High_Torque_Exposure_Reduction/README.md) | Torque-aware DQN/PPO; DQN demonstrations → BC → randomized PPO | Maintain climbing success while reducing joint load |
| [Localized obstacle avoidance](Localized_Simple_Obstacle_Avoidance/README.md) | Nine-joint residual SAC with causal gain scheduling | Traverse local obstacles while recovering support and maintaining stability |
| [Complex obstacle avoidance](25_Joints_Complex_Obstacle_Avoidance/README.md) | A2C Teacher; 25-joint BC + DAgger Student | Coordinate the whole body through challenging obstacle layouts |

These are separate experiments, not stages of one controller. They use different
observations, actions and success criteria; their rewards and success rates should
not be compared as a common benchmark.

## Quick start

**Required robot geometry:** STL meshes are not included in this repository.
Before running any demo, follow [robot asset setup](docs/ASSETS.md) to supply
the required files. Installing the environment alone is not sufficient.

Start at the repository root. Install Conda or Miniconda first:

```bash
conda env create -f environment.yml
conda activate g22-combined
```

If the environment already exists, activate it instead of creating it again.
The configuration pins Python 3.11.15, CPU PyTorch 2.14.1 on Linux x86_64, NumPy
2.4.6, MuJoCo 3.5.0, Gymnasium 1.2.3 and Stable-Baselines3 2.7.0.
See [environment.yml](environment.yml) for the full list.

The maintainer has verified all three modules in the recreated `g22-combined`
environment on Linux. The complex-obstacle Teacher and Student reproduced 1,339
and 1,242 control intervals on `dense_01`. The shared terminal output also showed
a valid successful localized-obstacle episode completing in 30.30 s; the maintainer
confirmed successful validation of all three torque-aware policies. These are
functional checks, not a rerun of the full benchmarks. Windows and macOS are not
claimed as tested. Installation needs internet access; numerical demos need no display.
Viewers require a desktop and working OpenGL. Only load trusted checkpoints.

Each block below starts at the repository root and returns there afterwards.

### 1. Torque-aware climbing

```bash
cd High_Torque_Exposure_Reduction
python validate.py
cd ..
```

This loads the final DQN → BC → PPO model for one complete episode. From the
module directory, use `python validate.py --render` to watch it, or
`python validate.py --agent dqn` / `python validate.py --agent ppo` for the other
saved policies.

### 2. Localized obstacle avoidance

```bash
cd Localized_Simple_Obstacle_Avoidance
python -m demo.compare
cd ..
```

This compares fixed gait F1 with the C1 residual controller. From the module
directory, `python -m demo.compare --controller c1 --render` opens the viewer.
This comparison has a different success certificate from ordinary validation.

### 3. Complex obstacle avoidance

```bash
cd 25_Joints_Complex_Obstacle_Avoidance/snake_rl_project
python training_variants/sensor_angle_student/export_episode.py --layout dense_01 --student --output work/check_student
cd ../..
```

Use a new output directory when repeating the export. From the same
`snake_rl_project` directory, run
`python training_variants/sensor_angle_student/export_episode.py --view --student`
for the interactive Student, or omit `--student` for the Teacher.

Trained policy checkpoints are included. The local tested copy contains the robot
meshes, but they are excluded from Git pending clarification of redistribution
terms. A fresh checkout must first supply the meshes as described in
[robot asset setup](docs/ASSETS.md). The separate Student dataset is needed for
offline retraining, not inference.

## Selected results

| Experiment | Observed result | Scope |
| --- | --- | --- |
| Final torque-aware policy vs. fixed rolling helix with 16 cm design pitch | High-load fraction **26.37% → 18.54%** (29.7% relative reduction) | Selected seed-43 policy; 24 shared variable-column scenarios; both methods succeeded in 24/24 cases |
| Complex-obstacle Teacher and Student | Teacher **38/40**; Student **34/40** successful layouts | Same 40 layouts; obstacle protrusion 0.9–1.0 robot body diameters |

For the first comparison, high load means torque magnitude ≥ 7.2 Nm (80% of the
9 Nm limit). The limit is unchanged. Reduced load is not a direct measurement of
battery endurance, motor temperature or service life. The comparison is against
the specified geometric baseline, not every tuned fixed gait.

Complex-obstacle results are recorded in the
[Teacher evaluation](25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/results/residual_local_radial_v3_success_A072_20261118/paired_random_090_100D/summary.json)
and [Student evaluation](25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/results/sensor_angle_student_A072_20261118/test_student.json).
The torque comparison is summarized in the [module documentation](High_Torque_Exposure_Reduction/README.md#5-load-metrics);
its full original benchmark logs are not bundled. A single demo is not a
reproduction of either benchmark.

## Repository guide

| Path | Contents |
| --- | --- |
| `High_Torque_Exposure_Reduction/` | DQN, PPO, BC, torque metrics and trained policies |
| `Localized_Simple_Obstacle_Avoidance/` | Residual SAC, gain scheduling and F1/C1 comparison |
| `25_Joints_Complex_Obstacle_Avoidance/` | A2C Teacher, BC/DAgger Student and obstacle evaluation |
| `environment.yml` | Shared environment specification |
| `Group_Demo_Video.mp4` | Combined simulation demonstration |
| [docs/DATA.md](docs/DATA.md) | Student dataset installation |
| [ATTRIBUTION.md](ATTRIBUTION.md) | Sources, AI assistance and licensing status |

Keep each module's package and relative asset paths intact. Run commands from the
stated directory; do not merge the similarly named Python packages.

## Training and reproducibility

Each module README provides training and evaluation commands. DQN/PPO generates
experience online. The complex-obstacle Student uses 77 demonstration trajectories
distributed separately; see [data instructions](docs/DATA.md). Localized SAC starts
from the bundled BC export. Its BC training is not included, and its training entry
point does not exactly recreate the historical demonstration actor's training run.

Code, checkpoints and simulation assets are preserved from the final submission.
Documentation is reorganized for public use. Course reports and raw console logs
are excluded. Historical JSON paths are now relative to the original module's
`snake_rl_project` directory; numeric results are unchanged. Training is stochastic
and does not guarantee identical weights or success on unseen scenes.

## Team

| Contributor | Main contribution |
| --- | --- |
| Xu Tianye | Torque-aware DQN/PPO, DQN → BC → PPO, randomized fine-tuning and load evaluation |
| Zhang Qingyi | Localized residual control and stability-oriented obstacle traversal |
| Shen Yili | A2C Teacher and 25-joint BC/DAgger Student for complex obstacle traversal |

The simulation and environment include shared group work. Repository hosting does
not imply sole authorship of all modules.

## Sources and licensing

See [ATTRIBUTION.md](ATTRIBUTION.md) and the retained module notices. DQN, PPO, SAC,
A2C, BC and DAgger are established methods, not new algorithms claimed here.
AI assistance was used in development, debugging, experiment tooling,
documentation, figures, video preparation and packaging.

No project-wide open-source license is granted. Third-party robot meshes are not
distributed in this repository; see [asset setup](docs/ASSETS.md) for the current
requirements and limitations.
