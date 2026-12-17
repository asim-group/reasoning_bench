# Franka Robotics Panda

[panda.urdf](panda.urdf) is expanded from the [Franka Robotics Panda Xacro](https://github.com/frankarobotics/franka_ros/blob/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description/robots/panda/panda.urdf.xacro) in `franka_description` 0.10.1 at commit `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`. It includes seven arm joints, the fixed flange, the hand, both sliding fingers and the tool centre point.

The [upstream inertia file](https://github.com/frankarobotics/franka_ros/blob/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description/robots/common/inertial.yaml) attributes the estimates to identification work by Gaz et al. The figures are estimates for simulation. They have not been calibrated against an individual robot.

## How to use it

```bash
reasoning-bench inspect-urdf reasoning_bench/assets/panda/panda.urdf
reasoning-bench inspect-urdf reasoning_bench/assets/panda/panda.urdf --task balance
reasoning-bench run --task balance --robot panda --policy predict --live
```

[Balance](../../../tasks/balance/) uses the URDF from `panda_link0` to `panda_hand` with the two finger slides and the rubber contact boxes. The two actuated fingers receive matching commands. Arm drive gains, finger force limits and contact parameters are simulation settings. The standalone URDF includes full collision geometry. The task only enables selected contacts. The tray and linked maze tasks use their own tools and simplified servo dynamics.

The preset uses home angles `0 0.5 0 -2.4 0 2.9 0.7853981633974483` in radians. A direct `--urdf` using an exact copy of this file selects the same hand frame and home by default. For modified files choose the serial endpoint explicitly with `--ee-link panda_hand`. The loader accepts only packaged visual geometry.

## Changes and reproducibility

[regenerate.py](regenerate.py) expands the original macros with the gripper and inertia enabled. It removes Gazebo extensions and transmissions, changes mesh paths to local filenames and configures MuJoCo to retain visual geometry and fixed frames. Every joint origin, limit, mass, inertia and collision shape comes from that expansion. The nine `collision_*.stl` files are byte-for-byte copies of the [upstream collision meshes](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description/meshes/collision).

The 26 visual meshes retain all 134,300 triangles from the [original COLLADA files](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description/meshes/visual). The script applies each node transform, groups faces by diffuse colour and writes SI-unit binary STL with recomputed face normals. The same two finger mesh files serve both jaws with the right finger rotated as in the original. The URDF includes original diffuse colours. [MuJoCo task materials](../../meshes.py) adjust brightness and highlights under the workbench lighting.

Recreate the files from the repository root with Git and uv. Running the benchmark requires no Xacro or ROS installation.

```bash
git clone https://github.com/frankarobotics/franka_ros.git runs/franka_ros
git -C runs/franka_ros checkout ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98
uv run --no-project --with xacro==2.1.1 --with numpy python reasoning_bench/assets/panda/regenerate.py runs/franka_ros
python -m unittest tests.test_bundled_urdf
```

## Attribution

The source description and meshes are distributed under [Apache 2.0](../../../third_party/franka.LICENSE). The following is the original [upstream notice](https://github.com/frankarobotics/franka_ros/blob/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/NOTICE).

```
franka_ros

Copyright 2023 Franka Robotics GmbH

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
