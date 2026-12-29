# Robot geometry setup

The current `main` branch includes the nine STL files required by the three
simulation modules. They were added in commit `2de45f1`; the earlier `v1.0.0`
source archive does not contain them. No separate mesh download is needed when
using current `main`.

## Source and academic use

This project uses robot geometry for non-commercial academic research and
demonstration. The upstream CAD model is **Snake Robot** by **HARI PRASANTH**,
published on GrabCAD: https://grabcad.com/library/snake-robot-5.

The team assembled and configured the robot for the simulation project.
This assembly work is distinct from authorship of the upstream CAD parts.

The project uses STL meshes for MuJoCo simulation, whereas the source model is
provided as SolidWorks parts and an assembly. Exact conversion settings and
subsequent geometry edits were not recorded in the publication materials;
the source-part mapping for `part1.STL` remains unconfirmed.
The upstream geometry is not claimed as original work by this team. This notice
does not claim explicit permission from the original designer or grant an MIT,
commercial-use, or other additional license for the third-party geometry.

Each module includes these three mesh files: `FinalEnd.STL`, `FinalHead.STL`, `part1.STL`.
They are stored in these directories:

- `High_Torque_Exposure_Reduction/snake_rl_project/a_simulator/meshes/`
- `Localized_Simple_Obstacle_Avoidance/gym_environment/assets/meshes/`
- `25_Joints_Complex_Obstacle_Avoidance/snake_rl_project/training_variants/radial_v3_fixed_gait/snake_rl_project/a_simulator/meshes/`

Keep these filenames and paths intact: the MuJoCo XML files reference them.
Mesh inclusion has not changed the algorithms, collision configuration or trained
policy files. Full validation from a clean public checkout remains pending.
