# Code attribution

Zhang Qingyi — Localized Simple Obstacle Avoidance, ME5418 Group 22.

The paths below identify project sources; they are not runtime dependencies.
Extraction, consolidation, adapters, entry points, checks and viewer integration
were AI-assisted. Repository location alone does not establish original authorship.

| Packaged file | Original source | Treatment |
| --- | --- | --- |
| `gym_environment/controller.py` | `openai_gym/b_controller/gait_controller.py` | adapted/extracted |
| `gym_environment/controller.py` | `openai_gym/b_controller/controller_interface.py` | adapted/extracted |
| `gym_environment/controller.py` | `closed_loop_adaptive/global_gait_control.py` | adapted/extracted |
| `gym_environment/sensors.py` | `imitation_learning/observations.py` | adapted/extracted |
| `gym_environment/sensors.py` | `student_joint_control/observations.py` | adapted/extracted |
| `gym_environment/sensors.py` | `closed_loop_adaptive/error_centric_training.py` | adapted/extracted |
| `gym_environment/safety.py` | `student_joint_control/residual.py` | adapted/extracted |
| `gym_environment/scene.py` | `joint_track_a_curriculum_multicritic_study/ENVIRONMENT/environment.py` | adapted/extracted |
| `gym_environment/scene.py` | `obstacle_arching_feasibility_study/large_obstacle_redesign_study/SCRIPTS/large_study.py` | adapted/extracted |
| `gym_environment/environment.py` | `openai_gym/c_environment/snake_climb_env.py` | adapted/extracted |
| `gym_environment/environment.py` | `closed_loop_adaptive/nonstationary_env.py` | adapted/extracted |
| `gym_environment/environment.py` | `closed_loop_adaptive/hierarchical_control.py` | adapted/extracted |
| `gym_environment/environment.py` | `joint_localized_rl_refinement_study/SCRIPTS/environment.py` | adapted/extracted |
| `gym_environment/settings.json` | `joint_localized_rl_refinement_study/CONFIGS/two_region9_training.json` | adapted/extracted |
| `gym_environment/settings.json` | `joint_residual_sac_study/CONFIGS/scenarios.json` | adapted/extracted |
| `gym_environment/settings.json` | `results/student_joint_control/incremental_drift_diagnostic/summary.json` | adapted/extracted |
| `neural_network/networks.py` | `student_joint_control/residual_rl.py` | adapted/extracted |
| `neural_network/networks.py` | `joint_localized_rl_study/SCRIPTS/networks.py` | adapted/extracted |
| `neural_network/networks.py` | `joint_track_a_curriculum_multicritic_study/SCRIPTS/policy.py` | adapted/extracted |
| `learning_agent/sac.py` | `joint_localized_rl_refinement_study/SCRIPTS/train.py` | adapted/extracted |
| `learning_agent/sac.py` | `closed_loop_adaptive/sac_training.py` | adapted/extracted |
| `learning_agent/train.py` | `joint_localized_rl_refinement_study/SCRIPTS/train.py` | adapted/extracted |
| `gym_environment/assets/scene.xml` | `openai_gym/a_simulator/helix_three_band_scene.xml` | copied byte-identically |
| `checkpoints/actor_0005000.pt` | `joint_localized_rl_refinement_study/CHECKPOINTS/two_region9/seed_9721/actor_0005000.pt` | metadata-only derivative; weights/normalization unchanged |
| `gym_environment/assets/meshes/part1.STL` | `openai_gym/a_simulator/meshes/part1.STL` | copied byte-identically |
| `gym_environment/assets/meshes/FinalHead.STL` | `openai_gym/a_simulator/meshes/FinalHead.STL` | copied byte-identically |
| `gym_environment/assets/meshes/FinalEnd.STL` | `openai_gym/a_simulator/meshes/FinalEnd.STL` | copied byte-identically |
| `demo/__init__.py` | N/A: new entry-point/package glue | AI-assisted integration |
| `demo/run_demo.py` | N/A: new entry-point/package glue | AI-assisted integration |
| `demo/validate.py` | N/A: new entry-point/package glue | AI-assisted integration |
| `gym_environment/__init__.py` | N/A: new entry-point/package glue | AI-assisted integration |
| `learning_agent/__init__.py` | N/A: new entry-point/package glue | AI-assisted integration |
| `neural_network/__init__.py` | N/A: new entry-point/package glue | AI-assisted integration |

| New/extended file | Source (repository-relative) | Treatment |
| --- | --- | --- |
| `gym_environment/controller.py` | `joint_track_a_curriculum_multicritic_study/ENVIRONMENT/environment.py` NOMINALS; `closed_loop_adaptive/global_gait_control.py` | add exact fixed targets; reuse existing gait |
| `gym_environment/c1.py` | `joint_causal_residual_scheduling_study/SCRIPTS/scheduler.py`; `joint_track_a_curriculum_multicritic_study/SCRIPTS/policy.py` FrozenC1 | faithful C1-only extraction; reset API; no C2 or log storage |
| `gym_environment/c1_detector.json` | `joint_causal_residual_scheduling_study/CONFIGS/matched_detector.json` | byte-identical frozen config |
| `gym_environment/comparison.py` | `joint_track_a_curriculum_multicritic_study/ENVIRONMENT/environment.py`; `ME5418_FINAL_RL_HANDOFF/code/src/environment.py` | reuse original task/contact/certificate bodies with packaged base; no research imports or disk cache |
| `demo/scenarios.json` | `ME5418_FINAL_RL_HANDOFF/code/configs/development_manifest.json`; `video_scenes.json` | three exact scenario definitions only |
| `demo/compare.py`, `demo/regression.py` | new entry-point/test glue | AI-assisted packaging; no originality claim |
| `checkpoints/joint_bc_inference.pt` | previous `G22_learning_agent_submission/checkpoints/joint_bc_inference.pt` | provided BC inference export, copied unchanged |
| `neural_network/networks.py:load_bc_actor` | `joint_localized_rl_study/SCRIPTS/networks.py:create` | encoder and selected mean-head transfer; fresh SAC log-standard-deviation |

The final SAC artifact is the existing metadata-only derivative; its weights and
normalizer are unchanged. The BC export includes its own frozen normalizer and
metadata (source epoch 186). BC export SHA-256:
`db2703ac61f355baec65102f52160936e0e6172bc437550c241b30d7d7f99d8d`.

The XML and three STL meshes retain their supplied bytes. The original supplied
notices did not establish the asset license. The maintainer clarified that only
a source reference is available, not a separate permission record. Meshes remain
local and are excluded from Git; see the [repository attribution record](../ATTRIBUTION.md).

`LICENSE_NOTICES/` retains the supplied Gymnasium, MuJoCo, NumPy and PyTorch
licenses. Installed distributions retain their own notices. SAC and behavior
cloning are established methods. No tutorial-specific copying was established;
this does not establish originality or certify the assignment's student-written
code percentage. Preserve these notices with the source and assets.
