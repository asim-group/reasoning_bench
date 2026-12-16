# Trossen WidowX 250 6DOF

The robot description, meshes and texture come from [Interbotix ROS Manipulators](https://github.com/Interbotix/interbotix_ros_manipulators/tree/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/interbotix_ros_xsarms/interbotix_xsarm_descriptions), commit `0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9`. The [upstream citation](https://github.com/Interbotix/interbotix_ros_manipulators/blob/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/CITATION.cff) credits Solomon Wiznitzer, Luke Schmitt and Matt Trossen. Copyright © 2023 Trossen Robotics. The [BSD-3-Clause license](../../../third_party/trossen.LICENSE) applies to these assets.

## Source and expansion

[wx250s.urdf.xacro](wx250s.urdf.xacro) is the original [arm description](https://github.com/Interbotix/interbotix_ros_manipulators/blob/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro). Its Git blob is `00b285d9b2f824ac53ff7f8c4c282887829eb4f1`. Every STL file and the PNG texture were checked against the Git blobs in the same commit.

[wx250s.urdf](wx250s.urdf) is the complete default expansion, including the gripper bar and fingers. To regenerate it, run the following command in this directory with Xacro 2.2.0 and PyYAML 6.0.5 installed.

```sh
xacro wx250s.urdf.xacro -o wx250s.urdf
```

The optional AR tag is disabled by default. Its native mesh is included for the corresponding Xacro option. The default expansion uses 10 distinct meshes for 11 visual geometries because the fingers share a file.

## Loading the meshes

Resolve the literal prefix `package://interbotix_xsarm_descriptions/` relative to this directory. The [meshes](meshes/wx250s_meshes) are unchanged binary STL files in millimetres. Apply the URDF scale of 0.001 once per axis and preserve each visual origin and rotation. The original [black texture](meshes/interbotix_black.png) is included. STL has no UV coordinates, so a renderer may need to supply a dark surface material.

For a standalone import check with MuJoCo 3.14.0, use the STL basenames as virtual file names. MuJoCo's default URDF loader uses the collision meshes, which share the same files as the visuals. It merges fixed frames and imports the fingers as separate prismatic joints. Set the right finger position to the negative of the left to reproduce the URDF mimic relation.

```python
from pathlib import Path
import mujoco

files = {p.name: p.read_bytes() for p in Path("meshes").rglob("*.stl")}
model = mujoco.MjModel.from_xml_string(Path("wx250s.urdf").read_text(), assets=files)
assert (model.nmesh, model.ngeom, model.njnt) == (10, 11, 9)
```

## Tool frames and clearance

For six-axis arm kinematics select `wx250s/base_link` through `wx250s/ee_arm_link`. The full description has 13 joints, including the gripper and fixed frames. The finger centre `wx250s/ee_gripper_link` lies 50.575 mm along the flange's local +X axis. The jaws open along local Y. The left finger travels from 15 to 37 mm and the right finger mirrors it. These joint coordinates measure slide positions. The inner pad surfaces at the finger centre are approximately 12.09 mm apart at minimum opening. A 10 mm handle needs about 1.05 mm of extra thickness per side for the visible pads to touch.

The [WidowX gripper configuration](https://github.com/Interbotix/interbotix_ros_manipulators/blob/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/interbotix_ros_xsarms/interbotix_xsarm_control/config/wx250s.yaml) specifies a 14 mm horn radius and 24 mm linkage. The [Interbotix SDK conversion](https://github.com/Interbotix/interbotix_ros_core/blob/main/interbotix_ros_xseries/interbotix_xs_sdk/scripts/xs_sdk_sim#L1492-L1502) gives the separate gripper motor angle from the left slide position. For instance, 15 mm corresponds to approximately −0.378 rad.
