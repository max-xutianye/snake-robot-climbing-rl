# Student policy for 25 absolute joint angles

The Student imitates the radial v3 Teacher with a fixed gait amplitude of 0.72, using the `best` checkpoint saved at 301,056 steps. At 20 Hz, the Student outputs 25 absolute target angles in head-to-tail order, each within ±π/3 radians. The MuJoCo position servos filter and apply these targets at 1 kHz.

## Sensor inputs and teacher demonstrations

At the start of each control step, the Student reads a sensor frame with 26 rows (one per link) and 25 channels. The channels in each row cover touch, motion, and joint state.

- Normal contact forces from eight tactile sectors around the link, the three components of the net contact force in link coordinates, and the total normal and tangential loads.
- Three-axis accelerometer and gyroscope readings in link coordinates.
- The outgoing joint's angle, angular velocity, torque, previous applied servo target, tracking error, and a flag indicating whether the link has an outgoing joint. The tail link has zeros in these fields.

Each frame uses readings from the latest physics step. The virtual tactile sensors sum forces from all contacts, including contact between parts of the robot.

The Student uses the eight most recent frames. Its onboard clock adds the sine and cosine of the gait phase and the fraction of the one-second warmup that has elapsed. The inference API takes only the onboard sensor frame. World coordinates, absolute height, obstacle positions, contact object identities, task scores, and the Teacher's observations are reserved for simulation, labeling, or evaluation.

The two branches in `student.pt` jointly determine the target angles. The first learns each joint's angle as a function of gait phase from Teacher demonstrations. The second uses the original Student's two-layer temporal convolutional network and sensor readings from neighboring links to predict a feedback correction of up to ±0.12 radians per joint. Both branches train together, and the final targets stay within the servo limits. During deployment, the Student generates its own phase from its control clock and runs independently of the Teacher and the `RollingHelix` controller.

The Teacher predicts a residual action every 50 ms and updates the absolute target angles every 1 ms within that interval. Each demonstration label records the target angles at the midpoint of the interval, after warmup blending and before servo filtering. The Student holds each prediction for the full 50 ms. Evaluation reports both the joint command error on Teacher trajectories and the success rate when the Student controls the robot.

## Inference and sensor export

Activate the shared `g22-combined` environment and run this Python example from `snake-robot-climbing-rl/25_Joints_Complex_Obstacle_Avoidance/`, the directory containing this module's `snake_rl_project/` folder. Call `reset()` at the start of each episode, then call `predict()` every 50 ms.

```python
from snake_rl_project.training_variants.sensor_angle_student.agent import AngleAgent

agent = AngleAgent("snake_rl_project/results/sensor_angle_student_A072_20261118/student.pt")
agent.reset()
# Supply raw_frame in the channel order and units defined by sensors.FEATURE_NAMES and sensors.FEATURE_UNITS.
target_rad = agent.predict(raw_frame)
```

Run the following commands from the directory containing this README. Layout names come from `layouts.json` in the paired evaluation suite.

```bash
conda activate g22-combined
run=../../results/sensor_angle_student_A072_20261118
out=../../work/student_checks
python export_episode.py --layout single_12 --output "$out/teacher_single_12"
python export_episode.py --student "$run/student.pt" --layout single_12 --output "$out/student_single_12"
python eval_student.py --model "$run/student.pt" --split test --output "$out/test_student.json"
```

For each control step, `sensors.csv` has 26 rows (one per link) and `commands.csv` has 25 rows (one per joint). Match the files using `step` and `time_s`. The export also includes the same data as arrays in `episode.npz` and lists column names and units in `schema.json`.

To watch the Student on a fresh single-obstacle or dense three-obstacle layout, use `--random single` or `--random dense` with `--view --student`. The [random course demo](../../../README.md#try-a-randomly-generated-obstacle-course) includes runnable examples and explains how to interpret a timeout.

## Training and evaluation

`collect.py` generates Teacher demonstrations for training and validation. `train.py` fits the Student. For dataset aggregation (DAgger), `collect.py --model <student_checkpoint>` queries the Teacher for target angles at states visited under Student control. The training, validation, and paired test layouts use separate seeds. JSON files alongside each round's weights record training settings and per-episode results.

Behavior cloning used 32 training layouts. Two DAgger rounds then collected states and Teacher commands on 18 new layouts each. Nine validation layouts measured joint angle error on Teacher trajectories and climbing performance under autonomous Student control. The final weights were frozen before testing on the 40 paired layouts. The selection record and checkpoint hashes are in `selection.json`.
