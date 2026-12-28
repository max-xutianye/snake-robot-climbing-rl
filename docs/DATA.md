# Student demonstration data

The three saved-model demos run without this download. Offline retraining of the
complex-obstacle Student requires `student-demonstrations.zip`.

## Availability

This is a local publication draft. The archive is prepared alongside the repository
in `snake-robot-climbing-rl-release-assets/`; it has not been uploaded. Before public
release, publish it as a GitHub Release asset and add the verified download link
here. No release URL is live yet.

Archive SHA-256:

```text
554de4a1fe5507c6050ffd102f46b1802502e4dfd44f16a5f27760821427b458
```

Check the downloaded copy with `sha256sum student-demonstrations.zip` before
extracting it.

## Install

Place the archive in the repository root, then run:

```bash
unzip -n student-demonstrations.zip
```

The archive contains the correct repository-relative structure. It restores these
directories beneath
`25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/results/sensor_angle_student_A072_20261118/`:

| Directory | Trajectories | Purpose |
| --- | ---: | --- |
| `data/train/` | 32 | Initial Teacher demonstrations for BC |
| `data/val/` | 9 | Validation demonstrations |
| `dagger/` | 18 | First aggregation round |
| `dagger2/` | 18 | Second aggregation round |

These 77 NPZ files are unchanged from the submission (about 134 MiB uncompressed).
They contain aligned sensor inputs and joint targets. They are ignored by Git;
the separate Teacher inference normalization NPZ remains in the main repository.

After extraction, follow [Student training](../25_Joints_Complex_Obstacle_Avoidance/README.md#train-the-student-with-the-bundled-data).
Collection scripts are also retained for generating new trajectories.
