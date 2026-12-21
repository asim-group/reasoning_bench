# Task 02 · Marble Maze

> Grasp both side handles, lift the tray and tilt it to roll the orange marble through the maze to the green target. Avoid the hole and hold the marble still with both hands raised.

![Two SO-101 arms lifting opposite handles while the marble rolls](studio.png)

[SO-101 close-up](detail.png) · [Render the pictured arms](../../docs/rendering.md#reproduce-the-task-images) · [Watch the SO-101 replay (MP4)](replay.mp4) · [Compare arms](../../docs/robots.md#compare-embodiments)

## Modalities and embodiment

| Setting | Evaluation setup |
| --- | --- |
| Default embodiment | Two SO-101 follower arms (`--robot so101`). Each arm has five powered joints and holds one side handle through a passive pivot. |
| Default URDF | Two identical copies of [so101.urdf](../../reasoning_bench/assets/so101/so101.urdf) · `base_link` to `gripper_link`, with the [original meshes](../../reasoning_bench/assets/so101/). |
| Intended modalities | Language, overhead RGB (`--rgb`), arm and tray proprioception, grip states and simulated wrist loads. |
| Additional state | The default includes tray-relative marble position and velocity. [Camera-only](#tracking-without-ball-coordinates) removes both and enables timestamped RGB. |
| Alternatives | [Paired I2RT YAM or WidowX arms](../../examples/arms/), `--robot taku`, `--robot panda`, `--robot carriage` or a [custom pair](../../docs/robots.md#a-custom-arm). |

## What it tests

**Physical reasoning and feedback control.** The marble keeps moving after the hands level the tray. A controller approaching a corner has to anticipate how much room it needs to brake. An early reversal can stop the ball short. A late one can send it into the pit. [Allevato, Pryor and Thomaz (2020)](https://sim.ece.utexas.edu/static/papers/allevato_IDETC2020.pdf) studied the dynamics of a physical and simulated labyrinth operated through tilt controls.

**Bimanual coordination.** Raising both hands lifts the tray. Raising one more than the other changes its slope. Both grips must remain engaged as the ball slows near the goal. [Cienfuegos et al. (2024)](https://pubmed.ncbi.nlm.nih.gov/39143119/) studied human coordination with a two-handed rolling-ball maze. Here a successful stop requires both grips to stay engaged while the marble settles inside the target.

**What the score can show.** Pair success measures whether the policy can steer and settle the marble on two routes. Explicit ball state allows feedback control without visual tracking. A successful rollout alone cannot establish that the policy learned a predictive physics model, tracked an occluded object or discovered a finger grasp.

Each 6 × 6 maze has a partner with the same start, goal and openings in the deck. In route pairs a distant gate swap changes the correct first corridor. [Inertia pairs](#runoff) instead keep the entire maze fixed. The [classic generator](layout.py) creates 12, 14 or 16 cell transitions with 7–13 turns. Dev and test hold out different combinations of turn counts.

```bash
reasoning-bench describe marble-maze
reasoning-bench run --task marble-maze --policy oracle --out runs/marble
reasoning-bench replay runs/marble --case mm-0000-A --video runs/marble.mp4
reasoning-bench run --task marble-maze --robot taku --rgb --policy my_policy.py:Policy
```

## Precision turns

The [API agent](../../docs/agents.md) chooses pickup and every timed tilt. Each decision receives the measured tray pose. By default it also receives marble motion. The controller leaves turning and braking to the model.

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --live \
  --model openrouter/google/gemini-3.6-flash
```

![The two SO-101 arms brake the marble before a narrow side exit. Continuing straight leads to the red hole.](precision.png)

[Watch the MuJoCo replay](precision.mp4) · [Layout generator](precision.py) · [Collision geometry](scene.py)

In the picture the marble is moving right. It must brake and turn towards the top of the tray through the gap just above it. Continuing right leads into the hole. Each precision route has **five to seven** such side exits. The 12 mm ball has **3 mm of clearance per side** through each 18 mm opening. At the other junctions, overshooting takes the ball into a branch where it can recover.

The wall tips are solid MuJoCo boxes. Gravity, friction, tilt limits, the 30 s budget and the goal hold are identical to classic. There is no penalty for a large tilt. Its effect depends on speed, direction and timing. The reference controller uses measured speed and adds a braking waypoint one cell before a narrow turn on a long approach.

Run the scripted solution with the two SO-101 arms, or let Astra set tilt and duration after pickup.

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --policy oracle --live
sh examples/astra/run.sh --task marble-maze --maze precision --robot so101 --direct-tilt --live
```

The [direct tilt interface](../../examples/astra/marble/#direct-tilt) leaves braking and the final hold to the agent. Omitting `--direct-tilt` gives Astra the original one-cell skills with built-in feedback. A custom policy uses the same five continuous commands in either layout mode.

Use `--maze classic` (default, IDs beginning with `mm-`) for the original runs. Precision uses `mp-` IDs and its own 10 dev pairs and 30 test pairs with 80 distinct solutions. Each route has 12 or 14 transitions. The smoke pair is part of dev. Both modes support the same covers and robot options. Compare scores within a mode.

### Can fixed tilts solve the maze?

We gave each controller the exact route and the same two SO-101 arms in Marble Maze v3. After the last pulse, each schedule gets up to two seconds of feedback to settle on the target. The table counts **completed episodes** including the 400 ms hold.

| Controller | [Classic test](../../docs/baselines/marble-classic-test.csv) | [Precision test](../../docs/baselines/marble-precision-test.csv) |
| --- | ---: | ---: |
| Full tilt for 750 ms per straight corridor | 22/60 | 0/60 |
| Full tilt with duration based on corridor length | 51/60 | 0/60 |
| Reference controller with measured position and velocity | 60/60 | 60/60 |

The timed schedule uses 50 ms plus 100 ms per cell before open turns and 750 ms elsewhere. At the end of the pulses, the marble was in the goal cell on 22 classic layouts with fixed durations and 50 with timed pulses. Final feedback brought it into the goal cell on one more timed run (`mm-7350-A`). Neither schedule reached the goal cell on precision layouts or completed the hold on its own.

These are engineering checks on two specific schedules. We used an early failure on a precision test turn to refine the reference controller's braking. The results do not measure model performance.

```bash
python tools/check_marble_control.py --maze classic --split test --jobs 4
python tools/check_marble_control.py --maze precision --split test --jobs 4
```

## Runoff

![Two SO-101 arms approaching a drop on the perforated tray, with a two-cell cover and overhead camera](runoff.png)

[Watch the camera-controlled replay](runoff.mp4) · [Recorded commands](../../docs/research/trials/runoff-panel-001/) · [Physics and control checks](../../docs/research/campaign.md#runoff)

**Brake before turning.** The 12 mm marble has to turn through an 18 mm gap. The floor ends 12 mm beyond the turn center. Each red border surrounds a real 24 × 30 mm hole through the deck. A fast pulse can carry the marble past the exit and into the opening. The simulator checks whether the ball falls below the deck. No speed penalty is added.

Run the signed-in Astra agent live on two physically different marbles, then compare with a [local vision controller](../../examples/runoff_marble.py) on the same pair.

```bash
reasoning-bench run --task marble-maze --robot so101 --maze runoff --ball paired \
  --camera-only --lighting panel --seeds 0 --model codex/gpt-6.3-astra \
  --max-calls 72 --timeout 175 --save-frames --out runs/inertia-agent --live

reasoning-bench run --task marble-maze --robot so101 --maze runoff --ball paired \
  --camera-only --lighting panel --seeds 0 --policy examples/runoff_marble.py:Policy \
  --out runs/inertia-vision --live
```

| Construction | What changes across A and B |
| --- | --- |
| `--ball solid` (default) | Same solid marble, two different routes. IDs start with `mr-`. |
| `--ball shell` | Same hollow marble, the same two routes as the solid run. |
| `--ball paired` | One route per seed. The two marbles have the same appearance, radius and mass. Their mass distributions differ. IDs start with `mi-`. |

Both marbles weigh 3 g. For the hollow one the material lies in a uniform 1.2 mm shell. Its larger moment of inertia means less linear acceleration at the same slope during rolling. The operator can select the comparison, but the policy gets no construction label. The motion after a tilt is evidence. Add `--occlusion simple` for two covered cells or `--occlusion medium` for nine.

The [development study](../../docs/research/trials/runoff-twins-001/) gives an example. The local visual controller solved all 20 uncovered episodes. Swapping the two command histories on the same board produced 15 falls and five misses. This demonstrates sensitivity to timing for this controller. It does not rule out more conservative fixed schedules.

## Passive gates

The final corridor ends at a purple vane. A spring returns it toward the centre. The two trials in a pair have identical visible geometry and opposite mechanical stops. A 12 mm marble cannot pass through either 8.5 mm gap without moving the vane. The policy controls the two SO-101 arms directly. It gets no gate angle, stop direction or marble position.

| Same view, left passage | Same view, right passage |
| --- | --- |
| ![Marble turns the gate on its left](../../docs/research/trials/escape-001/me-0000-A-turn.png) | ![Marble turns the gate on its right](../../docs/research/trials/escape-001/me-0000-B-turn.png) |

With `--maze turnstile`, a controller that tries both sides on a timer can recover from a wrong guess. With `--maze escapement`, two 2.6 mm wide slots catch a slow or blocked marble. There is a 12 mm wide strip of solid deck between them. The [example controller](../../examples/turnstile_marble.py) nudges the vane near the centre, retreats, then chooses a lane using the remembered motion. The grooves are part of the [contact geometry](turnstile.py). No code arrests the marble or penalizes a wrong guess.

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera perspective --maze escapement --wrist-sensors --seeds 0 \
  --model codex/gpt-6.3-astra --max-calls 72 --timeout 175 --save-frames \
  --out runs/escape-agent --live

reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera perspective --maze escapement --seeds 0 3 \
  --policy examples/turnstile_marble.py:Policy --out runs/escape-vision
python -m tools.check_turnstile runs/escape-vision --out runs/escape-replay.json
```

Replace `:Policy` with `:TimedPolicy` and use a fresh output directory to try the fixed retry schedule. Both use the camera to track the marble. [See the experiments](../../docs/research/campaign.md#passive-gates) for the controls, failed attempts and scope of the comparison.

### Take control just before the gate

`--start-at-gate` isolates the last manoeuvre on Escapement. MuJoCo executes a recorded approach from the table with both arms. The same commands run on both hidden stop directions. The robot takes over a moving tray with the last three camera exposures. The approach counts against the 600 ticks. Use `mean_policy_actions` to compare active control time.

| Contact model | Seeds | Approach ticks in seed order | Protocol |
| --- | --- | --- | --- |
| Original tiles | 0, 3, 364 | 268, 308, 304 | `escapement-continuation-v1` |
| `--union-deck` | 0, 3, 17, 18, 19, 20, 21, 22, 364 | 268, 308, 306, 302, 264, 264, 308, 267, 304 | `escapement-union-continuation-v1` |

| Perspective at 640 × 640 | Inspection at 960 × 960 |
| --- | --- |
| ![First visible gate response from the perspective camera](../../docs/research/trials/gate-inspect-001/perspective-me-0000-B-293.png) | ![Same pose from the inspection camera](../../docs/research/trials/gate-inspect-001/inspection-me-0000-B-293.png) |

The inspection camera changes the actual policy input. It uses a closer fixed view with 16 light samples per exposure. Use either camera on uncovered Escapement with the standard stand. Omit `--start-at-gate` for the full task.

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera inspection --maze escapement --start-at-gate --union-deck \
  --wrist-sensors --seeds 0 --model codex/gpt-6.3-astra \
  --max-calls 72 --timeout 175 --save-frames --out runs/gate-agent --live
reasoning-bench replay runs/gate-agent
python -m tools.check_turnstile runs/gate-agent --physics-only --out runs/gate-contact.json
```

See the [takeover trials](../../docs/research/campaign.md#taking-over-before-contact) for replay checks and the failure cases.

### See the contact shadow and estimate tray drift

The optional `skylight` camera uses the inspection lens and an off-axis source. The controller receives the 960 × 960 RGB images below. The simulation computes the same contact forces under either light. We [measured the lighting change](../../docs/research/trials/skylight/review.md) on matched motor trajectories.

| Inspection | Skylight |
| --- | --- |
| ![Marble near the gate under the inspection light](../../docs/research/trials/skylight/me-0000-B-268-inspection.png) | ![Shadow under the marble with off-axis lighting](../../docs/research/trials/skylight/me-0000-B-268-skylight.png) |

The two handle centers sit 30 mm above the tray origin. When the tray tilts, the handles' midpoint can move even if the tray center stays fixed. Add `--tray-estimate` to an agent with wrist sensors to report estimated center travel in millimeters and speed in millimeters per second. It combines public joint and orientation measurements. Grip flex and sensor rounding introduce errors.

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera skylight --maze escapement --start-at-gate --union-deck \
  --wrist-sensors --tray-estimate --seeds 0 --model codex/gpt-6.3-astra \
  --max-calls 72 --timeout 175 --save-frames --out runs/gate-skylight --live
reasoning-bench replay runs/gate-skylight
```

The camera and estimator are independent. Switch to `--camera inspection` to keep the original illumination or omit `--tray-estimate` for the raw wrist interface. The estimate supplies no marble coordinates, gate state or motor targets.

### Rolling across tile boundaries

Use `--union-deck` on SO-101 servo runs of Runoff, Turnstile or Escapement. The deck consists of adjoining boxes so that holes are physically open. A ball rolling across the join between two flat pieces can catch on a buried edge. This option treats the top as one continuous surface. Gravity, controller cadence, inertia and friction stay unchanged.

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera perspective --maze escapement --union-deck \
  --seeds 0 3 364 --policy examples/turnstile_marble.py:Policy --out runs/union
reasoning-bench replay runs/union
python -m tools.check_deck_seams --out runs/rolling-check.json
```

MuJoCo still computes the forces. When the sphere centre projects onto solid material, only that supporting box collides with it. Over a hole or groove, all the original edge contacts remain available. The [rolling tests](../../docs/research/campaign.md#why-can-a-marble-stop-on-a-slope) compare the result against a solid plate. The protocol records this option in the trial identity.

With `--start-at-gate --union-deck`, the simulator selects a [separate set of approach commands](gate_start_union.json) calibrated on this contact model. It checks the grip, marble position, speed and support at all three exposure times. An early vane contact or invalid handoff rejects the setup. The policy receives no additional marble state. To reproduce the [image exchange experiment](../../docs/research/campaign.md#taking-over-on-the-continuous-surface), run the RGB controller on the same initial conditions.

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera perspective --maze escapement --union-deck --start-at-gate \
  --wrist-sensors --seeds 0 3 364 --policy examples/turnstile_marble.py:EarlyRetreat \
  --out runs/union-gate
reasoning-bench replay runs/union-gate
python -m tools.check_turnstile runs/union-gate --swap-images --out runs/gate-swap.json
```

## Visual covers

Choose how much of the tray to hide with `--occlusion`. Omit the flag or pass `--occlusion none` for the full view. The images and counts below use classic layouts.

| `simple` | `partial` | `medium` | `hard` |
| --- | --- | --- | --- |
| ![Two cells near the centre](occlusion-simple.png) | ![Central plate over four cells](occlusion-partial.png) | ![Nine cells extending towards the goal](occlusion-medium.png) | ![Stepped plate over the gates with the goal left visible](occlusion-hard.png) |
| 2 × 1 strip | 2 × 2 square | 3 × 3 square | All distinguishing gates |
| 0/40 identical pairs | 0/40 identical pairs | 14/40 identical pairs | 40/40 identical pairs |

The counts compare the initial overhead images of both variants in each dev and test pair using the SO-101 arms. On `medium`, the smoke pair is one of the 14 where the first image alone cannot distinguish the two routes.

Run the [Astra agent](../../examples/astra/marble/) with two SO-101 arms and a signed-in Codex CLI.

```bash
sh examples/astra/run.sh --task marble-maze --robot so101 --occlusion simple --live
sh examples/astra/run.sh --task marble-maze --robot so101 --occlusion medium --live
```

The plates follow the tray and appear in the policy camera, live viewer and replay. Their placement is independent of the maze layout.

The plates add no mass or collisions. A plate can hide the ball or the pit. With the default feedback the policy still knows the ball's position and velocity. Combine a cover with `--camera-only` to test tracking through a blind turn.

## Tracking without ball coordinates

The agent gets up to three consecutive overhead images 50 ms apart. It must estimate speed before a narrow exit and predict how long the ball can coast under a cover. The same arm controllers still use inverse kinematics to execute each tilt. The privileged oracle is excluded from this condition.

| Default RGB after lift | Camera-only after lift | Camera-only under medium covers |
| --- | --- | --- |
| ![Default lighting](../../docs/research/trials/marble-camera/verification-samples/none-26-before.png) | ![Shorter shadows around the rail tips](../../docs/research/trials/marble-camera/verification-samples/none-26-after.png) | ![Opaque plates above the maze](../../docs/research/trials/marble-camera/verification-samples/medium-34-after.png) |

These are 640 × 640 policy images. The [camera profile](optics.py) uses a single overhead shadow, indirect fill lights and a textured worktop. The [sensor and visibility checks](../../docs/research/campaign.md#marble-maze-without-ball-coordinates) include subpixel motion, hidden walls and an occluded moving ball.

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --seeds 0 \
  --occlusion simple --camera-only --model codex/gpt-6.3-astra \
  --timeout 175 --max-calls 32 --save-frames --out runs/marble-camera --live

reasoning-bench run --task marble-maze --maze precision --robot so101 --seeds 0 364 53 \
  --occlusion simple --camera-only --policy examples/see_marble.py:Policy \
  --out runs/visual-controller
```

The first command uses the signed-in Codex CLI. The second runs a [local vision controller](../../examples/see_marble.py) without a model account. Use `--occlusion medium` for larger covers and compare both members of each pair.

### Softer shadows in the policy camera

Add **`--lighting panel`** to either camera-only command above. This averages 16 fixed light directions at the same simulation instant. It softens the tray shadow while preserving a short contact shadow at the wall tips. Each image takes 16 render passes. The simulated time between exposures remains 50 ms.

| Direct light | Panel approximation |
| --- | --- |
| ![Sharp shadow of the lifted tray](../../docs/research/trials/marble-panel/verification-samples/none-26-direct.png) | ![Broader shadow under the same lifted tray](../../docs/research/trials/marble-panel/verification-samples/none-26-panel.png) |

These are [measured policy exposures](../../docs/research/campaign.md#panel-lighting) with identical arm and ball states. The oblique spectator view keeps its single light. The original observation settings remain available without this option.

## Direct joint control

[Watch a two-arm replay](servo.mp4) · [Controller](../../examples/servo_marble.py) · [Mechanical checks and results](../../docs/research/campaign.md#direct-so-101-joints)

Use `--interface servo --camera-only` for direct control of both SO-101 arms. The CLI records this as the **servo** track. Each wrist starts on its handle at the calibrated home pose. The policy must engage both couplings, raise the tray and steer. The evaluator calls no inverse kinematics during reset or execution. The model receives no candidate poses, pickup routine, tilt command or marble coordinates.

```bash
reasoning-bench run --task marble-maze --robot so101 --maze runoff --ball paired \
  --interface servo --camera-only --seeds 0 --lighting panel \
  --model codex/gpt-6.3-astra --max-calls 72 --timeout 175 \
  --live --save-frames --out runs/servo-agent

reasoning-bench run --task marble-maze --robot so101 --maze runoff --ball paired \
  --track servo --camera-only --seeds 0 --policy examples/servo_marble.py:Policy \
  --out runs/servo-vision
reasoning-bench replay runs/servo-vision --case mi-0000-B --video runs/joints.mp4
```

Both use [ten incremental joint targets](../../docs/policies.md#direct-so-101-joints). The first command uses the signed-in Codex CLI. The second runs a scripted camera controller with fixed joint combinations calibrated from small motions. It loses track under covers. These commands illustrate two configurations. Match lighting, feedback frequency and decision budgets for comparisons.

The fingers are fixed at handle width. A grip command activates a compliant coupling. This setup tests coordinated motion under load and does not model finger closure or frictional slip. The stand uses a restraint during pickup and a clearance check after release. [The default track](#two-arm-control) has a different start and different controls.

Use `--support contact` to rest the tray directly on the two rails. The tray can lift or slip under load. Add `--wrist-sensors` independently to read the pad midpoint and both six-axis loads during control. These flags create separate evaluation conditions. The [fixture audit](../../docs/research/campaign.md#contact-stand) includes support compliance and pickup tests.

### Cycles policy camera

Use Blender on your PATH for path-traced 640 × 640 RGB during decisions. This option supports uncovered Runoff with the perspective servo camera and default lighting. The CPU worker keeps geometry in memory and updates poses from MuJoCo. Each exposure costs seconds of wall time. The simulation clock pauses during rendering.

| After lift | Moving through the maze |
| --- | --- |
| ![Cycles camera after lift](../../docs/research/trials/cycles-perspective/live-lift.png) | ![Cycles camera at step 224](../../docs/research/trials/cycles-perspective/live-move224.png) |

```bash
reasoning-bench run --task marble-maze --robot so101 --interface servo \
  --camera-only --camera perspective --renderer cycles --maze runoff --ball paired \
  --seeds 0 --policy examples/perspective_marble.py:Policy --out runs/cycles-vision
```

Small intensity differences can occur between renders of the same pose. For agent trials, include `--save-frames` to preserve exactly what the model saw. The [camera audit](../../docs/research/campaign.md#cycles-policy-camera) reports the discrepancies and remaining optical limitations.

For paired Cycles runs, add `--share-reset` to reuse the first exposure when both initial scenes, poses and render settings match exactly. The cache lasts one run and supports up to 32 pairs. Moving frames always render afresh. Independent image comparisons bypass the cache.

### Perspective camera

Add `--camera perspective` to a direct joint run. This puts both robot arms in the actual policy frames. The camera looks across the tray from 750 mm above the resting deck with a 32.5° vertical field of view. The lift changes image scale, perspective and shadows. In hard mode the stepped cover has an extra 6 mm of overhang at the internal seams to reduce oblique sightlines.

| Before pickup | After a 64 mm lift |
| --- | --- |
| ![SO-101 pair on the resting tray](../../docs/research/trials/perspective-001/perspective-reset.png) | ![Raised tray showing the robot hands and apertures](../../docs/research/trials/perspective-001/perspective-lift.png) |

These are panel-lit policy exposures. The [perspective controller](../../examples/perspective_marble.py) finds the four corner screws and estimates the board pose from each image. The original controller assumes a fixed overhead scale. The optics and materials remain simulation estimates pending physical camera measurements.

```bash
reasoning-bench run --task marble-maze --interface servo --robot so101 \
  --camera-only --camera perspective --maze runoff --ball paired --seeds 0 364 833 \
  --policy examples/perspective_marble.py:Policy --out runs/perspective
```

## Two-arm control

Each SO-101 wrist starts 32 mm above its handle. The grippers have separate grasp commands. A positive command within 1 mm of the handle engages a latch. The stand unlocks only when both latches engage. A negative command releases the corresponding handle.

The default setup and `--robot so101` include a passive pitch pivot at each handle. It lets the tray tilt without adding wrist motors. When passing the SO-101 file directly, add `--passive-pitch` to reproduce this setup. Record the pivot setting when comparing results with rigid grasps.

For your own pair, use `--urdf robot.urdf --ee-link wrist --pairing identical` with a suitable `--home`. The [YAM, WidowX and SO-101 examples](../../examples/arms/) show how to check both wrists.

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
| `marble` | Omitted with `--camera-only`. Otherwise tray-relative `[x, y, vx, vy]` in metres and m/s. The goal is at `[0.09, 0.09]`. |
| `robot` | Joint names, positions and velocities for both arms, left then right |
| `rgb` | Optional 640 × 640 overhead view. The oblique view is for replay only. |

With `--camera-only`, `rgb_history` contains up to two preceding frames, oldest first. `frame_times_ms` timestamps those frames followed by `rgb`. See [the policy interface](../../docs/policies.md#marble-maze-camera-feedback) for sensor precision and action timing.

## Physics and scoring

Both tray and sphere are free bodies. The 180 g tray carries a 3 g marble with 6 mm radius. Gravity is 9.81 m/s². MuJoCo integrates every millisecond with sliding, torsional and rolling friction. The 24 mm square opening goes through the floor. The [gravity tests](../../tests/test_gravity.py) check unrestrained free fall, weight carried by both wrists and acceleration on an inclined deck against the ideal solid-sphere result `5/7 × g × sin(tilt)`.

**Success** requires both hands attached, the tray at least 40 mm high and the marble within 8 mm of the target at less than 15 mm/s for 400 consecutive milliseconds. Release, dropping below 35 mm after lifting, losing the marble or falling through the pit ends the episode. The budget is 600 decisions, or 30 seconds.

The [oracle](control.py) reads the maze, plans waypoints at turns and uses measured position and velocity to brake. It is a privileged scripted controller. The simulator uses idealized handle latches and simplified servos. Finger friction and arm collisions remain outside this task. The contact model has not been calibrated to a physical tray.

### Check the marble's motion

Run `reasoning-bench check-physics` or add `--json` for the [full measurements](../../docs/baselines/marble-physics.json). The [check](../../reasoning_bench/physics_check.py) uses the deck from `mm-0000-A` on its stand without a robot. It measures free fall, drift on a level deck and rolling from rest at three fixed inclines. It repeats each measurement at half the timestep. Exit code 1 indicates a failed tolerance.

| Fixed incline | [Ideal rolling acceleration](https://openstax.org/books/university-physics-volume-1/pages/11-1-rolling-motion) | Measured acceleration | Travel in 300 ms |
| --- | ---: | ---: | ---: |
| 2.29° | 0.2802 m/s² | 0.2744 m/s² | 12.50 mm |
| 4.81° | 0.5879 m/s² | 0.5773 m/s² | 26.25 mm |
| 8.02° | 0.9778 m/s² | 0.9662 m/s² | 43.77 mm |

Free fall measured 9.81 m/s². Level drift stayed below 0.002 mm in one second. Halving the timestep changed travel by at most 0.074 mm. The ideal calculation assumes a uniform sphere rolling without slip or energy loss. The simulation includes contact friction. Measuring a real tray at the same angles would help calibrate rolling resistance and bounce.

**Slow tilts and wall contact.** The check also measures a sphere beside a rail, a coasting sphere and two loaded SO-101 trays. Prior to Marble Maze v3 and Four Marbles v2, the weight of the board could cancel a small command. The new controller estimates the load per wrist, applies motor compensation and corrects residual angle error using tray proprioception. All four balls remain passive. Spin friction at the hard rails uses a 10 µm contact length, down from 50 µm. This is a hard-contact estimate. The soft corner inserts retain their own friction.

| Same SO-101 smoke experiment | 0.8.0 | 0.9.0 |
| --- | ---: | ---: |
| Marble Maze roll after a level pickup | +0.14577° | +0.00003° |
| Marble Maze travel in 0.8 s at −0.15° commanded roll | 0.84 mm | 5.27 mm |
| Four Marbles maximum displacement after level pickup | 33.96 mm | 0.14 mm |
| Four Marbles actual roll with −0.15° requested | +0.03066° | −0.15080° |
| Fixed tray, 0.1° along a rail with 5° cross slope, 0.75 s | 1.11 mm | 2.44 mm |

The last row isolates friction on the stand, without the arms. An unobstructed ball rolls 3.34 mm over the same time and incline. A ball on level ground slows from 40 to 36.65 mm/s in 0.75 s. These results test the simulated mechanics. The contact coefficients still need measurements on a real tray.

**Reading the live viewer.** While the agent chooses a new action, the physics clock pauses and the display shows PAUSED. During playback, read actual roll, pitch and tray-relative speed in the lower bar. The oracle brakes before corners. If a wrist loses height it switches to gentler steering. Launch `reasoning-bench run --task marble-maze --robots so101 yam --policy oracle --split smoke` to compare arm responses.

## Reference replay

The [GPT-6.3 Astra example](../../examples/astra/marble/) shows what the planner sees, its six replies and how a scripted controller turns pickup and single-cell rolls into 373 continuous actions. [Watch both SO-101 episodes](../../examples/astra/marble/replay.mp4) or launch a new evaluation with a signed-in Codex CLI.

```bash
sh examples/astra/run.sh --task marble-maze --robot so101 --live
```

The [SmolVLA example](../../examples/smolvla/) compares a pretrained model, a steering-only variant with scripted pickup and the oracle on the same pair of SO-101 arms. The Astra and SmolVLA recordings use the previous physics protocol. Replay them with [the 0.8.0 checkout](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db).

With the default SO-101 pair and exact maps, the [scripted controller](../../docs/baselines/marble-so101-test.json) solved 60/60 test episodes and 30/30 pairs. Reproduce this with `reasoning-bench run --task marble-maze --policy oracle --split test`.

![Two SO-101 arms holding the tray beside the matching overhead observation](marble-maze.png)

The left panel shows the two SO-101 arms with passive handle pivots. The right panel shows the synchronized overhead image available to the policy with `--rgb`.
