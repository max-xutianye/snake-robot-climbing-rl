# Obstacle climbing with an A2C Teacher and a 25-joint Student

The Teacher uses the checkpoint selected at step 301,056 of the v3 success-rate curriculum. It learns corrections to a climbing gait with a fixed amplitude of 0.72. The Student commands 25 joint angles using onboard sensors. The selected Student (`phase`) was trained by behavior cloning followed by two rounds of dataset aggregation (DAgger).

Both models were tested on the same 40 obstacle layouts. The obstacles protruded from the pole by 0.9 to 1.0 times the robot's body diameter. The Teacher cleared 38 layouts and the Student cleared 34.

## Model files and configuration

The paths in this table are relative to the directory containing this README.

| Contents | Location |
|---|---|
| Teacher weights, optimizer state and normalization statistics | `snake_rl_project/checkpoints/residual_local_radial_v3_success_A072_20261118/best/` |
| Teacher training configuration and checkpoint selection record | `metadata.json` and `validation.json` in the Teacher checkpoint directory |
| Teacher training code, MuJoCo scene XML and meshes | `snake_rl_project/training_variants/radial_v3_fixed_gait/` |
| Default Teacher training configuration | `snake_rl_project/training_variants/radial_v3_fixed_gait/snake_rl_project/configs/a072.yaml` |
| Gait amplitude override and paired evaluation from the original run | `snake_rl_project/results/residual_local_radial_v3_success_A072_20261118/` |
| Final Student weights and input normalization statistics | `snake_rl_project/results/sensor_angle_student_A072_20261118/student.pt` |
| Student network, sensors and scripts for data collection, training, inference and evaluation | [Student code and README](snake_rl_project/training_variants/sensor_angle_student/README.md) |
| Student training settings and model selection records | `bc.json`, `dagger.json`, `dagger2.json`, `phase.json` and `selection.json` alongside `student.pt` |

The Teacher's `model.zip` contains the Stable-Baselines3 Advantage Actor-Critic (A2C) policy and optimizer state. Inference uses `normalization.npz` from the same directory. Training uses the normalization state saved in `vecnormalize.pkl`. The Student files `phase.pt` and `student.pt` are byte-for-byte identical. The other candidate weights and their validation reports are stored alongside them.

The separately distributed [Student dataset](../docs/DATA.md) contains 77 trajectories. The Teacher demonstrations include 32 training episodes in `data/train/` and 9 validation episodes in `data/val/`. Each DAgger round adds 18 episodes, stored in `dagger/` and `dagger2/` after extraction. Each NPZ file aligns onboard sensor readings, the control clock and 25 absolute joint-angle targets by control step. The main repository includes sensor and joint-command CSV files for both models on `single_12`, field definitions and units, and the layouts and per-episode results for all 40 paired tests. Raw console logs are omitted.

## Quick start with Conda

Start at the `snake-robot-climbing-rl/` repository root, one level above this module. All three modules share its Conda environment. Create it once, then activate it and start the Student demo on a desktop with a graphical display.

```bash
conda env create -f environment.yml
conda activate g22-combined
cd 25_Joints_Complex_Obstacle_Avoidance/snake_rl_project
python training_variants/sensor_angle_student/export_episode.py --view --student
```

MuJoCo opens a window showing the three obstacles in `dense_01`. On later runs, activate `g22-combined` and use the same working directory. The commands below also run the episode on a machine without a graphical display.

## Validate the installation

The bundled checkpoints were trained with PyTorch 2.7.0 and NumPy 2.2.6. On CPU with PyTorch 2.14.1, NumPy 2.4.6, MuJoCo 3.5.0, Gymnasium 1.2.3 and Stable-Baselines3 2.7.0, both checkpoints reproduced their original outcome and control-step count on each of the 40 paired layouts. The Teacher uses Stable-Baselines3 to train and load its A2C policy.

Run these commands from `snake_rl_project/` with the Conda environment active. Use a fresh output directory for each export.

```bash
code=training_variants/sensor_angle_student
python "$code/export_episode.py" --layout dense_01 --output work/check_teacher
python "$code/export_episode.py" --layout dense_01 --student --output work/check_student
```

The reference Teacher clears all three obstacles in 1,339 steps (66.95 s). The Student clears them in 1,242 steps (62.10 s). Each output directory contains `summary.json`, `sensors.csv` and `commands.csv`.

## Watch a live simulation

After installation, run either command from `snake_rl_project/` on a desktop with a graphical display. Both policies start on `dense_01`, the layout with three closely spaced obstacles shown in the comparison video. The window shows each control step at real-time speed, and the terminal prints the result when the episode ends.

```bash
# Student controlling 25 joints
python training_variants/sensor_angle_student/export_episode.py --view --student

# Best teacher
python training_variants/sensor_angle_student/export_episode.py --view
```

Add `--layout single_12` to watch the single-obstacle trial. Close the window to stop early. To save the sensor and joint traces as well, add `--output` followed by a new directory.

## Try a randomly generated obstacle course

From `snake_rl_project/`, run the Student on a fresh layout. **Neither model is guaranteed to clear a random course.** Each run makes one attempt and reports `success`, `failure` or `timeout`. On the separate 40-layout benchmark, the Best Teacher cleared 38 layouts (95%) and the Student cleared 34 (85%).

```bash
demo=training_variants/sensor_angle_student/export_episode.py

# One randomly placed obstacle
python "$demo" --random single --view --student

# Three closely spaced obstacles
python "$demo" --random dense --view --student
```

Remove `--student` from either command to run the Best Teacher. Obstacles protrude by 0.9 to 1.0 robot body diameters. With `--random` alone, half the layouts have a single obstacle, one quarter have three densely spaced obstacles and one quarter have three sparsely spaced obstacles. Use `--random complex` to draw either three-obstacle type or `--random sparse` for sparse spacing only.

Some dense layouts are difficult. A model can clear individual obstacles and still run out of time before it finishes the course. For example, on the benchmark layout `dense_08`, the Student fully cleared two of the three obstacles during the run and timed out at 1,800 control steps. The episode counts as a timeout. After a failure or timeout, try the same command a few more times without `--seed` to watch the model handle different layouts.

The window and terminal show the seed. To compare both policies on identical obstacles, specify the same type and seed for both runs.

```bash
python "$demo" --random dense --seed 42 --view
python "$demo" --random dense --seed 42 --view --student
```

Omit `--view` to run headlessly. Add `--output <new-directory>` to save the actual obstacle positions, model outcome and control-step count in `summary.json`, alongside the sensor and joint traces.

## Train the Teacher from scratch

Run the command below from `snake_rl_project/`. The default configuration in `a072.yaml` sets the gait amplitude to 0.72 and uses three obstacles per layout. The curriculum advances one stage when the Teacher succeeds on at least 8 of the 10 promotion seeds at the current difficulty. A separate set of fixed validation layouts determines which checkpoint is saved as `best`. To override individual settings, pass a YAML file containing those fields with `--config`. Relative output paths are resolved from the working directory.

```bash
python training_variants/radial_v3_fixed_gait/train.py --output-dir work/retrained_teacher
```

To resume Teacher training, add `--resume <checkpoint-directory>` and specify a new `--output-dir`. On resume, `--total-timesteps` specifies the number of additional training steps. Training restores the policy, optimizer, normalization statistics, curriculum stage and promotion counters, then reevaluates the policy for checkpoint selection in the new output directory.

## Train the Student with the bundled data

First install the separate [77-trajectory data archive](../docs/DATA.md). It is not
part of the main repository checkout. Saved-model demonstrations do not need it.

Run these commands from `snake_rl_project/` to reproduce the training sequence for the selected Student. Each stage writes its outputs to `work/retrained_student/`. The accompanying training and selection reports record the learning rates, batch sizes, seeds and model selection metrics.

```bash
code=training_variants/sensor_angle_student
run=results/sensor_angle_student_A072_20261118
out=work/retrained_student
mkdir -p "$out"
cp "$run/scene_config.json" "$out/"
python "$code/train.py" --data "$run/data" --output "$out/bc.pt" \
  --epochs 55 --samples-per-epoch 16384 --threads 4
python "$code/train.py" --data "$run/data" --extra "$run/dagger" \
  --initialize "$out/bc.pt" --output "$out/dagger.pt" \
  --epochs 65 --samples-per-epoch 16384 --threads 4
python "$code/train.py" --data "$run/data" --extra "$run/dagger" "$run/dagger2" \
  --initialize "$out/dagger.pt" --phase-readout --output "$out/student.pt" \
  --epochs 60 --samples-per-epoch 16384 --threads 4
python "$code/eval_student.py" --model "$out/student.pt" --split test --output "$out/test_student.json"
```

To collect fresh data, run `collect.py --run <new-directory>` for Teacher demonstrations. Use the same run directory with `--model <path-to-bc.pt>` for the first DAgger round and with `--round 2 --model <path-to-dagger.pt>` for the second. Keep the package directory structure when extracting it so the scripts can locate the weights, simulation assets and evaluation layouts.
