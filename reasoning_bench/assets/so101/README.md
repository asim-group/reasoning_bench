# SO-101 follower

The [follower URDF](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/so101_new_calib.urdf)
and [native meshes](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/assets)
come from TheRobotStudio/SO-ARM100 at commit `141aea7bcac2744d92998e30268c413202a56f96`.
The original [Apache License 2.0](../../../third_party/so101.LICENSE) applies.
The [manufacturer's calibration notes](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/README.md)
describe the joint zero convention.

We renamed `so101_new_calib.urdf` to [so101.urdf](so101.urdf) and kept its relative
`assets/` paths. The file contents and all 13 referenced binary STL files match
their upstream Git blob hashes. The URDF blob is `9552a231d8b23bed68ec15779eba620c5d875ec4`.
The meshes contain 322,564 triangles in total. The URDF reuses some meshes to
describe 17 visual parts. MuJoCo 3.14.0 loads the original files directly.

## Chain and gripper

The five arm joints run from `base_link` to `gripper_link`. The fixed
`gripper_frame_link` provides an optional tool offset. The sixth motor,
`gripper`, moves the jaw on a separate branch. Its joint angle is in radians.
The printed parts use the original yellow material and the servos use dark grey.
The benchmark supplies separate physics and task fixtures.

For a downward-facing wrist on Linked Mazes, the joint angles
`0,0.2,0.4,0.97080284,1.61946949` align the jaw's closing direction with the
board's Y axis. The wrist roll angle accounts for the native orientation of
the gripper. The five-joint chain has limited orientation control. On Marble
Maze, the tested vertical wrist configuration could lift and roll the tray
but could not match the pitch required by the rigid handles.
