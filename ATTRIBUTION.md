# Contributions, sources and licensing

## Project contributions

Xu Tianye developed the load-aware DQN/PPO and DQN → BC → PPO work;
Zhang Qingyi developed localized obstacle control; Shen Yili developed the
complex-obstacle Teacher/Student work. Simulation and environment development
include shared group contributions. The maintainer confirms the team's agreement
to public distribution; that agreement does not assign one license to all components.

Retain the [localized-control provenance table](Localized_Simple_Obstacle_Avoidance/CODE_ATTRIBUTION.md)
and [framework notices](Localized_Simple_Obstacle_Avoidance/LICENSE_NOTICES/).
These document sources, not a measured originality percentage.

## Algorithms and libraries

- DQN: Mnih et al., *Human-level control through deep reinforcement learning*,
  Nature (2015), https://doi.org/10.1038/nature14236.
- PPO: Schulman et al., *Proximal Policy Optimization Algorithms* (2017),
  https://arxiv.org/abs/1707.06347.
- PPO clipping, approximate KL `mean((ratio - 1) - log_ratio)` and the
  1.5-times-target-KL stop are also present in
  [Stable-Baselines3 v2.1.0](https://stable-baselines3.readthedocs.io/en/v2.1.0/_modules/stable_baselines3/ppo/ppo.html).
  The load-aware module does not call the SB3 training API. Similar formulas alone
  do not establish a historical source-code copying record.
- The complex-obstacle Teacher uses Stable-Baselines3 A2C. SAC, BC and DAgger are
  established methods, not algorithms originated by this project.
- PyTorch, NumPy, Gymnasium, MuJoCo and other dependencies retain their own licenses.

## Geometry and trained policies

The shared upstream robot geometry is credited in project materials to HARI
PRASANTH's GrabCAD *Snake Robot* model:
https://grabcad.com/library/snake-robot-5. The geometry is used for non-commercial
academic research and demonstration. This attribution is not a claim of explicit
permission from the designer or an additional license grant.
The team assembled and configured the simulation model. The current `main`
branch includes the project's STL meshes following the maintainer's confirmation
to publish them; see [geometry and attribution](docs/ASSETS.md). This records the
publication decision, not separate permission from the upstream designer.

The rolling-helix method follows Zhen, Gong and Choset, *Modeling Rolling Gaits of
A Snake Robot*, ICRA (2015), https://doi.org/10.1109/ICRA.2015.7139719.

Robot geometry and trained policies are distinct artifacts. The supplied policy
checkpoints contain weights and related state, not upstream CAD geometry. Their
bytes are retained without edits. Checkpoints may retain historical metadata.
The text-file privacy scan does not constitute a complete binary provenance audit.
Only load checkpoints from sources you trust.

## AI assistance

AI assistance was used in code development, debugging, experiment tooling,
documentation, figure and video preparation, integration and publication packaging.
The authors remain responsible for code, sources and results. This disclosure
does not replace attribution for reused code or assets.

## License status

No project-wide open-source license has been selected for this repository.
Public visibility is not a blanket license to reuse, modify or redistribute code.
Third-party assets and dependencies remain subject to their applicable terms.
