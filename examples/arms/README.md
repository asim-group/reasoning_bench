# Custom URDF examples

Run these commands from the repository root after [installation](../../README.md#quick-start). These arms use the same [URDF loader](../../reasoning_bench/urdf.py) as a local file. No model-specific solver or ROS install is required. The selected frame ends before the moving fingers. All three examples use radians.

```bash
reasoning-bench inspect-urdf examples/arms/yam.urdf

yam=(--urdf examples/arms/yam.urdf --ee-link gripper --home=0,1.875,1.1219,-0.8177,0,0)
widowx=(--urdf examples/arms/wx250s.urdf --ee-link wx250s/ee_arm_link --home=0,0.3,0.1,0,1.17,0)
so101=(--urdf examples/arms/so101.urdf --ee-link gripper_link --home=0,0.65,0.15,0.77080284,0)

reasoning-bench run --task linked-mazes --policy oracle "${yam[@]}"
reasoning-bench run --task linked-mazes --policy oracle "${widowx[@]}"
reasoning-bench run --task linked-mazes --policy oracle "${so101[@]}"
reasoning-bench run --task marble-maze --policy oracle --pairing identical "${yam[@]}"
reasoning-bench run --task marble-maze --policy oracle --pairing identical "${widowx[@]}"
reasoning-bench run --task marble-maze --policy oracle --pairing identical --passive-pitch "${so101[@]}"
```

The arrays work in bash and zsh. Add `--live` for the viewer. Use `--policy my_policy.py:Policy --rgb` to connect a camera-based policy. The privileged oracle is a scripted controller for testing the installation.

## Fit your own arm

1. Run `reasoning-bench inspect-urdf robot.urdf` to find the base, wrist and finger branches. Expand Xacro first.
2. Run `reasoning-bench inspect-urdf robot.urdf --ee-link wrist` with your wrist name. The output shows joint order, units and limits. Add `--base-link NAME` to skip a mobile base or torso.
3. Choose a bent home with room to move. Give one value for each moving joint on the path. Check IK before evaluating the policy.

```bash
reasoning-bench inspect-urdf examples/arms/yam.urdf --ee-link gripper \
  --home=0,1.875,1.1219,-0.8177,0,0 --task marble-maze --pairing identical
```

Linked Mazes samples all 175 combinations of column and pin rows, including positions separated by walls. Marble Maze checks pickup, approach and both wrists at three lift heights and nine tilt combinations. Each probe starts from the initial configuration. A failed initialization returns 2, partial reach returns 1 and full sampled reach returns 0. Passing these checks says nothing about path feasibility, settling time or the policy's accuracy. Use the actual rollouts for that.

For Marble Maze, `--pairing identical` places two copies of the original chain at separate fixed bases, preserving each joint axis, limit and home angle. The default `--pairing mirrored` reflects the left chain for a humanoid-style pair. This selects a single chain twice, even if the original file contains two different arms. Both setups use a task-specific tool and calibrated mounting position. The simulation saves the normalized chain and pairing in the run identity. Replay needs no original file.

## Measured compatibility

The [development results](../../docs/baselines/custom-arms-dev.json) use the default track on each task and the same privileged oracle. Add `--split dev` to the commands above. Both smoke episodes belong to the development split. We used smoke runs to select home poses, so these checks measure integration and control on known layouts. They are unsuitable for ranking trained models.

| Arm and attachment | Linked Mazes, discrete | Marble Maze, continuous |
| --- | ---: | ---: |
| I2RT YAM, rigid | 20/20 | 20/20 |
| Trossen WidowX 250 6DOF, rigid | 20/20 | 20/20 |
| SO-101, rigid | 20/20 | Pitch IK fails before scoring |
| SO-101, passive pitch at each wrist | Tray only | 3/20, one complete pair |

The SO-101's five arm joints can move and rotate the Linked Mazes tool with the chosen wrist orientation. The jaw is a separate finger joint. For Marble Maze, the rigid setup reaches pickup, lift and roll but fails pitch. To reproduce that check, omit `--passive-pitch` on the SO-101 command.

`--passive-pitch` places a freely rotating hinge on each wrist, parallel to the handle at home. Each 22 g adapter has ±0.35 rad of travel and 0.002 N·m·s/rad damping. IK accounts for that rotation. Only the ten arm motors receive commands. MuJoCo determines the hinge angles from the dynamics. The handles still latch rigidly to the grippers. This attachment changes the robot hash and is a separate hardware configuration.

The adapted SO-101 solved **both smoke episodes**. On the full development split it reached the 600-action limit in 17 episodes. A second home, `--home=0,0.35,0.4,0.3,0`, solved 6/20 and completed a different pair. Both configurations scored 10/100. The other scored configurations in the table solved 10/10 pairs. Each reported run was replayed from its saved actions.

## Source files

The importer uses the joint frames, axes and position limits. It ignores external mesh references, link inertias, transmissions and plugins. The viewer draws simplified links. MuJoCo uses benchmark servos, synthetic link masses and task-specific grips. Only the task fixtures and tools take part in the scored contacts. See the [control model](../../docs/robots.md#control-model).

| File | Source and changes | License |
| --- | --- | --- |
| [yam.urdf](yam.urdf) | [I2RT YAM v1](https://github.com/i2rt-robotics/i2rt/blob/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robot_models/arm/yam/v1/yam.urdf), original URDF including finger branches | [MIT, I2RT Robotics](../../third_party/i2rt.LICENSE) |
| [wx250s.urdf](wx250s.urdf) | [Trossen WidowX 250 6DOF](https://github.com/Interbotix/interbotix_ros_manipulators/blob/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro), default Xacro values resolved, six arm joints and fixed flange retained. The parsed chain matches the complete Xacro expansion. | BSD-3-Clause, Trossen Robotics, included in the URDF |
| [so101.urdf](so101.urdf) | [TheRobotStudio SO-101 follower](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/so101_new_calib.urdf), new calibration, renamed and trailing whitespace removed | [Apache-2.0](../../third_party/so101.LICENSE) |
