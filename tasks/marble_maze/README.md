# Task 02 · Marble Maze

> Grasp both side handles, lift the tray and tilt it to roll the orange marble through the maze to the green target. Avoid the hole and hold the marble still with both hands raised.

![G1 holding the two handles and the corresponding overhead observation](marble-maze.png)

## What it tests

A rolling marble keeps moving after the hands level the tray. The controller must plan a route, coordinate both wrists and brake before a corner or the hole. Each 6 × 6 maze has a partner with the same start, goal and pit. A distant gate swap changes the correct first corridor. The [generator](layout.py) creates 12, 14 or 16 cell transitions with 7–13 turns. Dev and test hold out different combinations of turn counts.

```bash
reasoning-bench describe marble-maze
reasoning-bench run --task marble-maze --robot g1 --policy oracle --out runs/marble
reasoning-bench replay runs/marble --case mm-0000-A --video runs/marble.mp4
reasoning-bench run --task marble-maze --robot taku --rgb --policy my_policy.py:Policy
```

## Two-handed control

The [G1 upper body](../../reasoning_bench/assets/g1/) has two seven-joint arms on a fixed torso. Each wrist starts 32 mm above its handle. The two grippers have separate grasp commands. A positive command within 1 mm of the handle engages a rigid latch. The stand unlocks only when both latches engage. A negative command releases the corresponding handle.

At **20 Hz** return five numbers in `[-1, 1]`, ordered as `[left_grip, right_grip, left_lift, right_lift, roll]`. The robot faces the viewer, so its left hand is on the right of the overhead image.

| Input | Effect |
| --- | --- |
| Both grips | Use positive values to close, zero to keep the current latch state, negative to open. |
| Left and right lifts | Each maps linearly from −1…1 to 0…90 mm. Their mean sets the tray height, capped at 68 mm. Their difference sets pitch. Lowering the robot’s left hand rolls the marble toward positive X. |
| Roll | A positive value rolls the marble toward negative Y. Both tilt axes are limited to ±0.14 rad. |

Start with `[1, 1, -1, -1, 0]` until both grips engage. Then `[1, 1, 0.42, 0.42, 0]` requests a level lift to 63.9 mm. Tilting starts once the tray clears 40 mm. The target moves by at most 0.11 m/s vertically and 1.2 rad/s in tilt. The [controller](bimanual.py) computes both arm configurations using damped inverse kinematics. Joint servos and two mechanical constraints transmit motion to the tray.

## Observations

| Key | Measurement |
| --- | --- |
| `proprio` | Left wrist height above its zero reference, right wrist height, tray height, roll, pitch and the local X/Y angular velocities, in SI units |
| `grips`, `grasped` | Two latch states and their conjunction |
| `wrist_load_n` | Vertical reaction at each grasp in newtons |
| `marble` | Tray-relative `[x, y, vx, vy]` in metres and m/s. The goal is at `[0.09, 0.09]`. |
| `robot` | Joint names, positions and velocities for both arms, left then right |
| `rgb` | Optional 640 × 640 overhead view. The oblique view is for replay only. |

## Physics and scoring

Both tray and sphere are free bodies. The 180 g tray carries a 3 g marble with 6 mm radius. Gravity is 9.81 m/s². MuJoCo integrates every millisecond with sliding, torsional and rolling friction. The 24 mm square opening goes through the floor. The [gravity tests](../../tests/test_gravity.py) check unrestrained free fall, weight carried by both wrists and acceleration on an inclined deck against the ideal solid-sphere result `5/7 × g × sin(tilt)`.

**Success** requires both hands attached, the tray at least 40 mm high and the marble within 8 mm of the target at less than 15 mm/s for 400 consecutive milliseconds. Release, dropping below 35 mm after lifting, losing the marble or falling through the pit ends the episode. The budget is 600 decisions, or 30 seconds.

The [oracle](control.py) reads the maze, plans waypoints at turns and uses measured position and velocity to brake. It is a privileged scripted controller. The simulator uses idealized handle latches and simplified servos. Finger friction, arm collisions, walking and whole-body balance remain outside this task. The contact model has not been calibrated to a physical tray.

## Reference replay

The feedback controller solved [60/60 G1 test episodes](../../docs/baselines/marble-g1-test.json) with exact maps. Reproduce this with `reasoning-bench run --task marble-maze --policy oracle --robot g1 --split test`.

![Studio rendering of the two-handed G1 replay from frame 50](studio.png)

The studio image uses recorded MuJoCo transforms. Blender Cycles adds surface finishes, lighting and an illustrative sensor housing in the hollow head mesh. These changes apply only to the exported image. The benchmark policy receives the MuJoCo observation above.

After the smoke run, execute the following from the repository root with Blender 5.2 on your path.

```bash
python tools/export_studio.py runs/marble --case mm-0000-A --out runs/studio.json
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/studio.json --frame 50 --out runs/studio.png
```

For a 25 fps sequence use `--frame all --out runs/frames`. Set `--device METAL` or `--device CUDA` when available. Choose `--no-housing` to show the unfilled sensor mount.
