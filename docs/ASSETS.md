# Robot geometry setup

The trained policies and the third-party robot geometry are different artifacts.
Policy checkpoints are included. CAD-derived STL files remain in the tested local
copy but are excluded from Git until their redistribution terms are clarified.
A fresh checkout cannot run the MuJoCo scenes without these files.

The report credits HARI PRASANTH's GrabCAD *Snake Robot* model:
https://grabcad.com/hari.prasanth-10. This is a provider-profile reference, not a
verified direct download or a license grant. The exact source item and any export
steps needed to reproduce the project meshes remain to be documented. Do not
assume that arbitrary files from that profile are compatible substitutes.

If you already hold an authorized copy of the project's geometry, supply these
three files without renaming them: `FinalEnd.STL`, `FinalHead.STL`, `part1.STL`.
Each of the following directories needs the same three files:

- `High_Torque_Exposure_Reduction/snake_rl_project/a_simulator/meshes/`
- `Localized_Simple_Obstacle_Avoidance/gym_environment/assets/meshes/`
- `25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/training_variants/radial_v3_fixed_gait/snake_rl_project/a_simulator/meshes/`

The XML files and algorithms have not been changed to bypass this requirement.
Until the exact geometry acquisition instructions are available, the public
checkout should not be described as fully self-contained.
