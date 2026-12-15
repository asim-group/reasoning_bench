# G1 upper body visuals

The [benchmark URDF](g1.urdf) includes the kinematic chain to both palm frames and references the local meshes. See [robot selection](../../../docs/robots.md#bundled-robot-descriptions) for the home poses and scope of the model.

The sixteen STL files are unmodified from [Unitree Robotics' G1 description](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots/g1_description/meshes). Their Git blob hashes were checked against this revision. See the [BSD 3-Clause license](../../../third_party/unitree.LICENSE) for the copyright notice, terms and disclaimer.

The meshes represent the torso, head, shoulders, elbows and wrists. The simulation supplies its own tool and tray. No mesh is loaded from a user-provided URDF.
