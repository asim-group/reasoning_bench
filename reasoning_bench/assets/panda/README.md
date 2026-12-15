# Franka Emika Panda arm meshes

The [benchmark URDF](panda.urdf) includes the kinematic chain to the hand mount and references the local meshes. See [robot selection](../../../docs/robots.md#bundled-robot-descriptions) for the home poses and scope of the model.

`link0.stl` through `link7.stl` are modified visual meshes derived from
[Google DeepMind's MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda)
at commit `fb36886b3023db08c198264e1e9956ab202c3e3b`. Menagerie credits
[Franka Emika's original Panda description](https://github.com/frankaemika/franka_ros/tree/develop/franka_description).
The meshes retain the [Apache License 2.0](../../../third_party/franka.LICENSE).

## Changes for Reasoning Bench

We checked all 49 visual OBJ files against their Git blob hashes at the pinned
commit. For each arm link, we combined the visual parts listed in
[panda.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda/panda.xml)
in their original local coordinates. Blender 5.2.2 welded coincident vertices
at a tolerance of 0.1 micrometres, removed degenerate edges, recalculated
normals and simplified the surfaces by edge collapse. We exported one binary
STL per link, omitting material assignments, the hand and the fingers.
Each STL header identifies the modification.

The eight files contain 28,997 triangles. Loading them in MuJoCo reproduced
every original link's bounding box to within 0.18 mm per coordinate. Attach each
mesh to its matching body in metres with identity rotation and zero translation.
Use these meshes for display only. The benchmark defines contact geometry separately.
