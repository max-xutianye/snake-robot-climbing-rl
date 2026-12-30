<div align="center">

# Snake Robot Climbing with Reinforcement Learning

**Three control strategies. Two climbing challenges. One shared simulation platform.**

MuJoCo · PyTorch · DQN / PPO / SAC / A2C · Behavioural Cloning

[Watch the demo](Group_Demo_Video.mp4) · [Run a model](#quick-start) · [Results](#selected-results) · [Team](#team)

</div>

![Project overview: load reduction, stable local traversal and complex obstacle traversal](docs/images/project-overview.svg)

A snake robot must maintain contact to climb, manage actuator load, and negotiate
changes in the surface. Our NUS ME5418 Group 22 project explores these challenges
through three complementary controllers.

**Included on current main:** trained policies, robot meshes and validation scripts.
[Student training data](docs/DATA.md) is available separately.
All reported experiments are simulations, not hardware validation.

---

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

**Use the latest `main` branch.** It includes the robot meshes and saved policies.
The older `v1.0.0` source archive predates the mesh addition; its separate Student
training-data asset remains usable. See [geometry and attribution](docs/ASSETS.md).

Install Conda or Miniconda, then clone the repository and create the environment:

```bash
git clone https://github.com/max-xutianye/snake-robot-climbing-rl.git
cd snake-robot-climbing-rl
conda env create -f environment.yml
conda activate g22-combined
```

If the environment already exists, activate it instead of creating it again.
The configuration pins Python 3.11.15, CPU PyTorch 2.14.1 on Linux x86_64, NumPy
2.4.6, MuJoCo 3.5.0, Gymnasium 1.2.3 and Stable-Baselines3 2.7.0.
See [environment.yml](environment.yml) for the full list.

<details>
<summary>Validation status and platform requirements</summary>

The maintainer has verified all three modules in the recreated `g22-combined`
environment on Linux. The complex-obstacle Teacher and Student reproduced 1,339
and 1,242 control intervals on `dense_01`. The shared terminal output also showed
a valid successful localized-obstacle episode completing in 30.30 s; the maintainer
confirmed successful validation of all three torque-aware policies. These are
functional checks, not a rerun of the full benchmarks. Windows and macOS are not
claimed as tested. Installation needs internet access; numerical demos need no display.
Viewers require a desktop and working OpenGL. Only load trusted checkpoints.
A clean-download validation of the public repository is still pending.

</details>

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

Trained policies and robot meshes are included on current `main`. The separate
Student dataset is needed for offline retraining, not inference.

## Selected results

[![Three simulation comparisons. High-load fraction fell from 26.37% to 18.54%. In the 80 mm replay, F1 took 48.05 s and C1 took 44.70 s. Teacher and Student cleared 38 and 34 of 40 layouts, respectively.](docs/images/selected-results.svg)](https://max-xutianye.github.io/snake-robot-climbing-rl/)

**[Explore Interactive Results ↗](https://max-xutianye.github.io/snake-robot-climbing-rl/)** · [Download the offline HTML](docs/index.html?raw=1)

- **Actuator load.** The selected seed-43 policy reduced the high-load fraction
  by **29.7%** relative to a fixed rolling helix with a 16 cm design pitch.
  Both completed all 24 shared variable-column scenarios.
- **Local obstacle.** F1 and C1 both cleared the 80 mm obstacle and recovered
  support in the [video80 replay](Localized_Simple_Obstacle_Avoidance/demo/scenarios.json).
  The times describe one paired demonstration, not an independent benchmark.
- **Complex obstacles.** The Teacher and Student faced the same 40 layouts
  with protrusions of 0.9–1.0 body diameters. The largest gap was on closely
  spaced obstacles, where the Teacher cleared 9/10 and the Student 5/10.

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

No project-wide open-source license is granted. Robot CAD provenance, the team's
simulation assembly, and third-party asset notices are documented in
[geometry and attribution](docs/ASSETS.md).
