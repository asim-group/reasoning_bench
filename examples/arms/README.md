# Manufacturer URDFs in MuJoCo

These frames are from Marble Maze after the two wrists lifted the tray. Each link, motor housing and gripper uses the manufacturer's mesh. The YAM's multicoloured finish comes directly from its CAD export.

| [I2RT YAM v1](../../reasoning_bench/assets/yam/) | [Trossen WidowX 250 6DOF](../../reasoning_bench/assets/wx250s/) | [SO-101 follower](../../reasoning_bench/assets/so101/) |
| --- | --- | --- |
| ![YAM pair](yam.png) | ![WidowX pair](wx250s.png) | ![SO-101 pair](so101.png) |
| 6 arm joints, 9 visual parts | 6 arm joints, 11 visual parts | 5 arm joints, 17 visual parts |

## Run the examples

After [installation](../../README.md#quick-start), run these from the repository root. Omit `--live` for headless evaluation. Each name selects a complete, bundled URDF with a calibrated home. The command prints its asset hash.

```bash
reasoning-bench run --task linked-mazes --robot yam --policy oracle --live
reasoning-bench run --task linked-mazes --robot wx250s --policy oracle --live
reasoning-bench run --task linked-mazes --robot so101 --policy oracle --live

reasoning-bench run --task marble-maze --robot yam --policy oracle --live
reasoning-bench run --task marble-maze --robot wx250s --policy oracle --live
reasoning-bench run --task marble-maze --robot so101 --policy oracle --live
```

Replace `--policy oracle` with `--policy my_policy.py:Policy --rgb` to run a camera-based policy. The privileged oracle is a scripted controller. The viewer shows the robot beside the task camera. As in other benchmark configurations, the overhead policy camera excludes the arm geometry.

The direct URDF path works too. These files are byte-identical copies of the packaged descriptions. Use the [package folders](../../reasoning_bench/assets/) for third-party tools that need the adjacent mesh files.

```bash
reasoning-bench inspect-urdf examples/arms/yam.urdf
reasoning-bench inspect-urdf examples/arms/yam.urdf --task marble-maze
reasoning-bench run --task marble-maze --policy oracle --urdf examples/arms/yam.urdf --live
```

## Source and verification

| Original file | Bundled file | License |
| --- | --- | --- |
| [I2RT YAM v1](https://github.com/i2rt-robotics/i2rt/blob/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robot_models/arm/yam/v1/yam.urdf) | [Original URDF](yam.urdf), including both fingertips | [MIT](../../third_party/i2rt.LICENSE) |
| [Interbotix WidowX Xacro](https://github.com/Interbotix/interbotix_ros_manipulators/blob/0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9/interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/wx250s.urdf.xacro) | [Full default expansion](wx250s.urdf) of the [original Xacro](../../reasoning_bench/assets/wx250s/wx250s.urdf.xacro), including the bar, linkage and fingers | [BSD-3-Clause](../../third_party/trossen.LICENSE) |
| [TheRobotStudio SO-101 new calibration](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/so101_new_calib.urdf) | [Renamed original URDF](so101.urdf), including the moving jaw | [Apache-2.0](../../third_party/so101.LICENSE) |

The [native importer](../../reasoning_bench/native.py) uses MuJoCo's URDF reader, preserves fixed link frames and resolves only packaged assets. The [regression checks](../../tests/test_native.py) compare the actual task models with a separate direct MuJoCo import. They check visual part names and transforms, masses, inertias, joint axes, limits and mesh hashes. The run records `arm.native` and `arm.asset_sha256` under the `urdf` robot identity. Replay validates those assets.

## What the simulation models

Both tasks use the original robot geometry, link masses and inertia tensors, joint ranges and effort bounds. The benchmark supplies fixed mounts, gravity compensation, rotor armature and position servos. Servo gains are benchmark settings, selected using scripted runs. The URDF speed tags do not act as hard velocity caps.

The jaws stay at a calibrated opening. The controller acts on the arm joints. Linked Mazes uses a rigid coupling to the centre collar. Marble Maze mounts two identical arms, with independent handle latches. Finger friction, arm collisions and self-collision are outside the contact model. The ball, walls, free tray and task contacts still use MuJoCo physics.

The SO-101's separate jaw joint cannot pitch the wrist. With rigid attachments the five arm joints fail the tray pitch check before scoring. The Marble Maze default and `--robot so101` include an unpowered pivot at each handle. Only ten arm motors receive commands. This experimental grasp adapter has a distinct robot hash. To reproduce it with a file path, run `reasoning-bench run --task marble-maze --policy oracle --urdf examples/arms/so101.urdf --passive-pitch`.

## Development checks

Add `--split dev` to repeat these [recorded evaluations](../../docs/baselines/native-arms-dev.json). Counts are solved episodes out of 20. Both episodes in a pair must succeed to earn credit. Smoke cases are included in dev. These are integration checks on familiar layouts with the privileged oracle.

| Model | Linked Mazes, discrete | Marble Maze, continuous | Mean simulated time in Marble Maze |
| --- | ---: | ---: | ---: |
| I2RT YAM | 20/20 | 20/20 | 11.091 s |
| Trossen WidowX 250 | 20/20 | 20/20 | 7.968 s |
| SO-101 with passive pitch on the tray | 20/20 | 20/20 | 8.253 s |

Marble Maze v3 compensates for the tray load at the wrists. If the measured tray height deviates by more than 4 mm during steering, the [oracle](../../tasks/marble_maze/control.py) switches to gentler tilts. This helps the YAM arms stay in control under the URDF's 1 N·m joint limits. The earlier [chain-only measurements](../../docs/baselines/custom-arms-dev.json) used synthetic inertias and generic grippers. They describe the previous model and have different hashes.

## Fit another URDF

1. Expand Xacro first. Run `reasoning-bench inspect-urdf robot.urdf` to see the tree.
2. Run `reasoning-bench inspect-urdf robot.urdf --ee-link wrist` with your own wrist name. Add `--base-link NAME` to skip a mounting frame.
3. Choose a bent home with one value per movable joint, in order. Pass `--home=q1,q2,...` and `--task linked-mazes` or `--task marble-maze --pairing identical` to check reach. The checks sample 175 linked grid poses or 29 two-handed tray poses. They test static IK. Rollouts test tracking and settling.

The three verified files are recognized by their full contents. Other files use the portable [kinematic-chain loader](../../reasoning_bench/urdf.py), which extracts joint geometry and position limits, displays generic links and uses benchmark inertias. That mode does not load external meshes or plugins. The CLI identifies the mode when starting a run.
