# 04 · Four Marbles

[Task directory](../) · [Watch the MuJoCo replay](replay.mp4) · [Reproduce the images](../../docs/rendering.md#reproduce-the-task-images) · [Controller](predict.py)

> Grasp both handles, lift the tray and tilt it to settle one marble in each of the four corner pockets. Keep all four marbles still at the same time with the tray raised.

| [Two SO-101 arms](replay.mp4) | [The last approach](detail.png) |
| --- | --- |
| ![Two yellow SO-101 arms holding a tray with four orange marbles](studio.png) | ![Three marbles inside corner pockets and one rolling down the left edge](detail.png) |

**How many marbles are settled here?** At 7.00 s in [the replay](replay.mp4), three marbles appear to be in place. Only **two** count. The upper-left marble is moving at 38 mm/s inside its pocket, above the 15 mm/s limit. The fourth is rolling toward the lower-left pocket at 128.4 mm/s. By 7.75 s its speed is down to 32.8 mm/s and the upper-left marble has settled.

## Run it

After [installation](../../README.md#quick-start), the [API agent](../../docs/agents.md) can pick up the tray, set a tilt and see all four velocities and pocket occupancies after each pulse.

```bash
reasoning-bench run --task four-marbles --live --model openrouter/google/gemini-3.6-flash
```

The local feedback controller and the signed-in Codex CLI example are also available.

```bash
source .venv/bin/activate
reasoning-bench describe four-marbles
reasoning-bench run --task four-marbles --policy precision --live --out runs/four-live
reasoning-bench replay runs/four-live --case fm-0000-A --video runs/four-live.mp4

# GPT-6.3 Astra
sh examples/astra/run.sh --task four-marbles --live
```

The [Astra interface](../../examples/astra/tilt.py) picks up the tray and automatically uses direct tilt. Astra receives the overhead image, measurements and recent commands with their outcomes. It chooses up to three consecutive tilt pulses before seeing new feedback. Each pulse lasts 50–250 ms with up to 8° per axis. Astra handles braking and settling. Simulation pauses during inference.

## What it tests

**One tilt moves four marbles.** A tilt toward an empty pocket can roll a seated marble back out. The policy has to choose which marble to steer next and how strongly to tilt. [Becker et al.](https://erikdemaine.org/papers/Tilt_ALGOSENSORS2013/) studied moving many particles with a common input. Here rolling inertia, collisions and shallow pockets make timing part of the task.

**Bimanual coordination.** Raising both hands lifts the tray, while a height difference changes pitch. The arms must keep both handles engaged through braking and settling. [Cienfuegos et al.](https://pubmed.ncbi.nlm.nih.gov/39143119/) investigated human coordination in a two-handed maze. Four Marbles adds simultaneous control of four interacting objects.

## Direct joint control

In `four-marbles-servo-v1`, the policy closes the two couplings, raises the tray and steers ten SO-101 motors. The wrists start aligned with the handles. There is no automatic lift, IK action or suggested joint target. The optional tray estimate derives travel and speed from the same rounded robot readings available to the agent.

```bash
reasoning-bench run --task four-marbles --robot so101 --interface servo --camera-only \
  --seeds 0 --union-deck --camera skylight --wrist-sensors --tray-estimate \
  --model codex/gpt-6.3-astra --max-calls 128 --timeout 175 --live --out runs/four-agent

reasoning-bench run --task four-marbles --robot so101 --interface servo --camera-only \
  --seeds 0 1 2 --union-deck --ball paired --wrist-sensors \
  --policy examples/four_servo.py:Policy --out runs/four-inertia
reasoning-bench replay runs/four-inertia
```

Only the camera shows the four balls and pockets. Each decision gets up to three successive 640 × 640 images with timestamps, arm state, pad Jacobians, tray angles and grip readings. The evaluator keeps the seating flags private. Python policies return two grip values and five target increments per arm, each within ±0.05 rad per 50 ms. The model tool uses milliradians and repeats the increments each tick of a multi-tick call. The simulation pauses during inference.

| Default overhead RGB | `--camera skylight` |
| --- | --- |
| ![Lifted tray with four marbles near the centre](../../docs/research/trials/four-optics/pickup-classic.png) | ![Same pose under a broad light showing both SO-101 grippers](../../docs/research/trials/four-optics/pickup-skylight.png) |

These are raw policy observations. The [skylight option](optics.py) combines 16 light samples at one pose. A gripper can hide a brass fastener. Use [the three-corner controller](../../examples/four_rail.py) for this view. The camera remains orthographic and depth is difficult to judge from a single frame.

For a model operating the motors directly, add `--servo-monitor --wrist-sensors` to let a [height or handle moment warning](../../docs/agents.md#what-the-agent-controls) interrupt a repeated command. This is a separate evaluation condition. All ten increments still come from the agent.

- `--union-deck` removes collisions with internal edges between flat tiles while retaining the four pocket openings, sloped faces and ball contacts. The [shallow ramp check](../../docs/research/trials/four-rolling.json) found a spurious reversal without this option. Use the same setting throughout a comparison.
- `--ball paired` gives A and B the same starting positions and pockets. Two solid spheres and two hollow spheres swap diagonals. All four have the same finish, 3 g mass and 6 mm radius. The initial images match exactly. Their rolling accelerations differ. [Measurements and limitations](../../docs/research/campaign.md#four-marbles-under-direct-joint-control) include the sensitivity to the physics timestep.

## Interior pockets

The two interior layouts use the direct SO-101 interface and automatically enable the continuous deck. The camera images below show the actual observations at the same tick of a controlled tilt.

| `--maze stagger` | `--maze shallow` |
| --- | --- |
| ![Four 18 mm openings offset from the corners](../../docs/research/trials/four-diffuse/stagger-diffuse-41-diagonal.png) | ![The same arrangement with 26 mm openings and mixed depths](../../docs/research/trials/four-diffuse/shallow-diffuse-41-diagonal.png) |
| The pockets sit away from the rails. Each square opening is 18 mm wide and 0.48–0.56 mm deep. | The same centres have 26 mm openings. Two opposite pockets are 0.40 mm deep, the others 0.90 mm. A tilt can eject two balls and keep a third seated. |

The [generator](stagger.py) rotates, reflects and jitters the pattern. Without `--ball paired`, A and B reflect the starting cluster across one axis and the seats across the other. With it, only the hollow sphere assignments change within each pair. The camera can show the slopes. No depth labels or numerical occupancy reach the policy.

```bash
reasoning-bench run --task four-marbles --maze shallow --robot so101 --interface servo \
  --camera-only --ball paired --seeds 0 1 2 --wrist-sensors \
  --policy examples/four_shallow.py:Policy --out runs/shallow

reasoning-bench run --task four-marbles --maze stagger --robot so101 --interface servo \
  --camera-only --ball paired --seeds 0 --camera skylight --wrist-sensors --tray-estimate \
  --model codex/gpt-6.3-astra --max-calls 128 --timeout 175 --live --out runs/stagger-agent
```

Use `--camera diffuse` for the pictured 16-sample view. It removes the visible spin of the polygon mesh on unmarked spheres and applies a fixed optical blur to the whole frame. The camera still resolves ball translation. The [controlled trials](../../docs/research/campaign.md#interior-pockets-and-mixed-depths) compare a short pulse, a longer release with visual feedback, and a second physics timestep. A real tray and matched camera recordings are still needed to measure transfer.

### Deflect

![The two U-shaped guards open toward the rails, away from the starting cluster](../../docs/research/trials/four-deflect/deflect-0.png)

The two deep pockets now have fixed U-shaped guards. A ball rolling from the centre meets a backplate. Steer around one side, slow down near the rail and reverse through the mouth. The same tilt can roll a ball out of either shallow pocket. Two balls can jam in one channel. All four must stay seated together for 400 ms.

The image above is a [Cycles policy observation](../../docs/research/trials/four-deflect/optics.json) from seed 0. The following example uses the **overhead** camera. It estimates guard locations from dark pixels around the visible inserts. It switches to a detour after 16 slow observations and can push two trapped balls apart.

```bash
reasoning-bench run --task four-marbles --maze deflect --robot so101 --interface servo \
  --camera-only --ball paired --wrist-sensors --seeds 0 1 2 \
  --policy examples/four_deflect.py:Policy --out runs/deflect
reasoning-bench replay runs/deflect
```

For a live agent trial using the signed-in Codex CLI, run

```bash
reasoning-bench run --task four-marbles --maze deflect --robot so101 --interface servo \
  --camera-only --ball paired --wrist-sensors --seeds 0 --camera perspective \
  --model codex/gpt-6.3-astra --max-calls 128 --timeout 420 --save-frames \
  --out runs/deflect-astra --live
```

Add `--renderer cycles` for path-traced agent observations. The [fixture audit](../../docs/research/campaign.md#deflect) separates single-pocket reachability from the full four-ball task.

#### Shorter steps near impacts

Add `--refine-impacts` to either Deflect command and choose a new output directory. The simulator estimates closing speed from the previous millisecond of motion. A fast approach to a guard, outer wall or another marble can trigger 16 ms of integration at 0.125 ms per step. Later approaches can extend the interval. The detector excludes individual socket facets and the deck.

Motor targets, dwell and safety decisions retain their 1 kHz timing. The wrist estimator averages the eight force and torque samples per refined millisecond into its usual 10 ms window. Peak handle loads include the intermediate steps. The reported tray contact force still samples at 1 kHz. `refined_ms` and `impact_triggers` are evaluator metrics. Keep these runs separate from fixed-step scores.

### Perspective camera

These are the 640 × 640 policy images after the same 41 motor commands. The oblique lens covers 32.5° vertically. The tray grows in the image during pickup. Cycles makes the sloping faces and ball shadows easier to see. Brightness also changes with position on the tray.

| MuJoCo | Blender Cycles |
| --- | --- |
| ![Shallow tray and arms viewed by the MuJoCo camera](../../docs/research/trials/four-perspective-001/native-shallow-41.png) | ![The same raised tray with illuminated slopes and ball shadows](../../docs/research/trials/four-perspective-001/shallow-41.png) |

```bash
reasoning-bench run --task four-marbles --maze shallow --robot so101 --interface servo \
  --camera-only --camera perspective --wrist-sensors --ball paired --seeds 0 1 2 \
  --policy examples/four_perspective.py:Policy --out runs/four-perspective

reasoning-bench run --task four-marbles --maze shallow --robot so101 --interface servo \
  --camera-only --camera perspective --renderer cycles --wrist-sensors --ball paired --seeds 0 \
  --policy examples/four_perspective.py:Policy --out runs/four-cycles
```

Cycles requires Blender on PATH. It renders every requested exposure before the policy acts. Each frame took about 6–10 seconds in the camera audit. Paired inertia trials automatically reuse an exact matching Cycles reset. This prevents a one-level change in a few RGB channels between independent renders from distinguishing twins. Later ball motion comes from MuJoCo. [The example controller](../../examples/four_perspective.py) uses the known camera calibration, visible rail fasteners and measured tilt to locate the tray.

## Robot and policy interface

The default pair uses two copies of the [SO-101 follower URDF](../../reasoning_bench/assets/so101/so101.urdf) and [original meshes](../../reasoning_bench/assets/so101/). Each arm has five powered joints and a passive pivot at the handle. Use `--robot yam`, `wx250s`, `panda`, `taku` or `carriage` to change the setup, or [load a custom pair](../../docs/robots.md#a-custom-arm).

On the default continuous track, a [custom policy](../../docs/policies.md) receives language, proprioception and the following measurements. Adding `--rgb` keeps the numeric state available. The tray is fully visible.

| Observation | Measurement |
| --- | --- |
| `marbles` | Four `[x, y, vx, vy]` rows in metres and m/s relative to the tray. Positive X points right and positive Y points up. |
| `pockets`, `occupied` | Four centre coordinates in metres, clockwise from the lower left, and one settled flag per pocket. Any marble can occupy any pocket. |
| `proprio` | Left and right wrist heights, tray height, roll, pitch and two angular velocities in SI units |
| `grips`, `grasped`, `wrist_load_n` | Individual latch states, whether both are engaged and vertical load at each handle in newtons |
| `robot`, `rgb` | Joint state for simulated arms and an optional 640 × 640 overhead image |

Return `[left_grip, right_grip, left_lift, right_lift, roll]` in `[-1, 1]` at **20 Hz**. The [two-arm controls](../marble_maze/#two-arm-control) are shared with Marble Maze.

1. Send `[1, 1, -1, -1, 0]` until both grippers latch. Negative grip values release the handles.
2. Send `[1, 1, 0.42, 0.42, 0]` for a level lift to 63.9 mm. The arms can tilt once the tray clears 40 mm.
3. Lower the robot's left hand relative to its right to accelerate the marbles toward positive X. Positive roll accelerates them toward negative Y. Each tilt axis is limited to ±0.14 rad.

## Physics, variations and scoring

[MuJoCo](scene.py) integrates the 180 g tray and four free 3 g spheres of 12 mm diameter at 1 ms intervals under gravity of 9.81 m/s². Four sloping faces form each 18 mm square recess. The round brass rims are visual markers. Gravity, contact and friction keep marbles in place. A collision or a steep tilt can eject them. The [physics tests](../../tests/test_four_marbles_physics.py) check momentum transfer, settling and escape.

Four Marbles v2 compensates for the tray load at both wrists and corrects tilt errors using measured tray angles. In the [SO-101 check](../../docs/baselines/marble-physics.json), the largest displacement across the four marbles was 0.14 mm after a level pickup. A −0.15° roll command over the next 0.8 s moved the marbles 5.64–5.73 mm toward positive Y. Run `reasoning-bench check-physics` to repeat these measurements. The [Marble Maze comparison](../marble_maze/#check-the-marbles-motion) shows how the shared tray controller changed.

The [generator](layout.py) mirrors the starting cluster between paired episodes. Compact pairs share 1.10 mm deep pockets. In spread pairs, A has 0.95–0.98 mm deep pockets. B moves their centres 2 mm inward on each axis and reduces the depth by another 0.05 mm. The public observation provides the centres and omits the depths.

**Success** requires both grips engaged and the tray at least 40 mm high. For **400 consecutive milliseconds**, every pocket must contain a marble within 4.5 mm of the pocket centre and moving below 15 mm/s in the plane. Each marble must also sit more than 0.3 mm below its normal rolling height. Losing a marble, releasing a handle after pickup or lowering the lifted tray below 35 mm ends the attempt. The budget is 1,200 actions, or 60 simulated seconds.

The evaluator reports the number seated at the end and the highest number seated simultaneously. A pair scores only if both episodes succeed. Smoke contains one dev pair. Dev has 10 pairs and test has 30.

## Does the amount of tilt matter?

The [precision controller](predict.py) selects the nearest available marble and pocket, slows the approach using measured velocity and limits steering to 0.045 rad. It can start steering the next marble while the previous one settles. We changed one part of that controller at a time on the same SO-101 smoke pair.

| Controller | Solved | Actions per episode | Best simultaneous count | Count at end |
| --- | ---: | ---: | ---: | ---: |
| Precision | 2/2 | 201 in A, 199 in B | 4 | 4 |
| Replace marble velocities with zero | 0/2 | 1,200 | 1 | 0 |
| Scale every nonzero tilt to 0.14 rad in its chosen direction | 0/2 | 1,200 | 1 | 0 |

The [full smoke measurements](../../docs/baselines/four-marbles-controls.json) cover one pair. The [comparison script](../../tools/check_four_marbles.py) keeps the occupancy flags available in all three conditions.

On the separate test split, the unmodified controller solved **60/60 episodes and 30/30 pairs** in a mean of 10.203 simulated seconds per episode. See the [test results](../../docs/baselines/four-marbles-test.json).

```bash
python tools/check_four_marbles.py --split smoke --jobs 4
reasoning-bench run --task four-marbles --policy precision --split test --out runs/four-test
reasoning-bench replay runs/four-test
```

**Scope.** These are scripted control results. A policy can solve this task using numeric feedback alone, so success by itself cannot establish visual tracking or a learned world model. The simulator uses idealized handle latches and simplified servos. It omits finger friction and arm collisions. The contact parameters have yet to be calibrated against a physical tray.
