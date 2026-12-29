# Robot geometry setup

The trained policies and the third-party robot geometry are different artifacts.
Policy checkpoints are included. CAD-derived STL files remain in the tested local
copy but are excluded from Git until their redistribution terms are clarified.
A fresh checkout cannot run the MuJoCo scenes without these files.

## Source and academic use

This project uses robot geometry for non-commercial academic research and
demonstration. The upstream CAD model is **Snake Robot** by **HARI PRASANTH**,
published on GrabCAD: https://grabcad.com/library/snake-robot-5.

The project uses STL meshes for MuJoCo simulation, whereas the source model is
provided as SolidWorks parts and an assembly. Exact conversion settings and
subsequent geometry edits were not recorded in the publication materials;
the source-part mapping for `part1.STL` remains unconfirmed.
The upstream geometry is not claimed as original work by this team. This notice
does not claim explicit permission from the original designer or grant an MIT,
commercial-use, or other additional license for the third-party geometry.

If you already hold an authorized copy of the project's geometry, supply these
three files without renaming them: `FinalEnd.STL`, `FinalHead.STL`, `part1.STL`.
Each of the following directories needs the same three files:

- `High_Torque_Exposure_Reduction/snake_rl_project/a_simulator/meshes/`
- `Localized_Simple_Obstacle_Avoidance/gym_environment/assets/meshes/`
- `25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/training_variants/radial_v3_fixed_gait/snake_rl_project/a_simulator/meshes/`

The XML files and algorithms have not been changed to bypass this requirement.
Until the exact geometry acquisition instructions are available, the public
checkout should not be described as fully self-contained.
