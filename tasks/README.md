# Task directory

Open a task for its prompt, variations, controls and scoring rules. Tasks 01–04 use paired evaluation. The [Panda manipulation lab](lab/) adds 16 single-episode tasks and a generator.

Twelve paired Panda experiments sit outside the original 20 tasks. [Scale Transfer](lab/#scale-transfer) tests spatial alignment and weighing an object in flight. [Flywheel](lab/#flywheel) tests inertial sensing and the timing of a wrist release. [Bayonet](lab/#bayonet) tests visual alignment and spring-loaded insertion. [Reversing Rail](lab/#reversing-rail) tests direction and gear inference from a probe, followed by a single delivery. [Pendulum Dock](lab/#pendulum-dock) tests whether the robot can estimate a hidden swing period and brake in time. [Moving Catch](lab/#moving-catch) tests interception after a hidden change in drag. [Keyhole Track](lab/#keyhole-track) requires a precise height change under a slotted plate. In the [enclosed version](lab/#enclosed-key), the robot must probe for hidden obstructions. [Inertial Trim](lab/#inertial-trim) tests how the arm controls a sliding payload by accelerating and braking. [Offset Socket](lab/#offset-socket) tests active inspection and alignment, [Load Share](lab/#load-share) tests continuous placement for a requested load split, [Ballast Bridge](lab/#ballast-bridge) tests load inference from touch and [Blind Brake](lab/#blind-brake) tests precision strikes under hidden friction and ballast.

| [01 · Linked Mazes](linked_mazes/) | [02 · Marble Maze](marble_maze/) |
| --- | --- |
| [![Trossen WidowX arm guiding the bar across both mazes](linked_mazes/studio.png)](linked_mazes/) | [![Two SO-101 arms holding opposite tray handles](marble_maze/studio.png)](marble_maze/) |
| [Trossen WidowX 250](../reasoning_bench/assets/wx250s/wx250s.urdf) · 6 joints | [Two SO-101 followers](../reasoning_bench/assets/so101/so101.urdf) · 2 × 5 joints |
| [![The gripper moves the orange and blue pins together](linked_mazes/detail.png)](linked_mazes/) | [![The arms tilt the maze under the orange marble](marble_maze/detail.png)](marble_maze/) |
| **Inputs** · RGB, tool pose and move feedback | **Inputs** · RGB, wrist loads and [optional ball coordinates](marble_maze/#tracking-without-ball-coordinates) |
| Move the bar or one pin at a time. Plan both paths together and infer hidden walls. | Brake before [narrow side exits](marble_maze/#precision-turns). Adapt to [hidden rolling inertia](marble_maze/#runoff) on a perforated deck. |
| [Watch the replay](linked_mazes/replay.mp4) | [Watch the replay](marble_maze/replay.mp4) |

| [03 · Balance](balance/) | [04 · Four Marbles](four_marbles/) |
| --- | --- |
| [![Panda probing the balance](balance/studio.png)](balance/) | [![Two SO-101 arms balancing an open tray with four marbles](four_marbles/studio.png)](four_marbles/) |
| [Franka Panda](../reasoning_bench/assets/panda/panda.urdf) · 7 arm joints and 2 fingers | [Two SO-101 followers](../reasoning_bench/assets/so101/so101.urdf) · 2 × 5 joints |
| [![The beam, red needle and identical cubes](balance/detail.png)](balance/) | [![Three marbles inside pockets and a fourth rolling toward the empty corner](four_marbles/detail.png)](four_marbles/) |
| **Inputs** · Needle readings or RGB, gripper pose | **Inputs** · RGB, four positions and velocities, pocket occupancy and wrist loads |
| Choose a cube and distance for each probe. Infer the hidden load and predict how the balance will settle. | Every tilt affects all four marbles. Steer the last one into place while keeping the others in their pockets. |
| [Watch the replay](balance/replay.mp4) · [Compare three weights](balance/contact.mp4) | [Watch the replay](four_marbles/replay.mp4) |

## [05–20 · Panda manipulation lab](lab/)

| [Assembly](lab/#assembly) | [Mechanisms](lab/#mechanisms) | [Sliding and impacts](lab/#sliding-and-impacts) |
| --- | --- | --- |
| [![Panda placing a deck](lab/gallery/span-bridge.png)](lab/#assembly) | [![Panda operating an index wheel](lab/gallery/index-wheel.png)](lab/#mechanisms) | [![Selective domino cascades](lab/gallery/domino-fork.png)](lab/#sliding-and-impacts) |
| Infer mass, align pins and build stable structures. | Operate mechanical interlocks, springs, dials and levers. | Reason about motion after release, momentum transfer and contact geometry. |

Use the [Franka Panda](../reasoning_bench/assets/panda/panda.urdf) with RGB, public measurements and joint feedback. [Browse all 16 tasks](lab/) · [Watch joint control](lab/twin-pin.mp4) · [Generate a new task](lab/#design-loop)

## Run the default arms

These commands use the [Astra agent](../examples/astra/) and require a signed-in Codex CLI. Four Marbles automatically uses direct tilt after pickup.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
sh examples/astra/run.sh --task four-marbles --live
reasoning-bench run --task friction-lift --level 3 --model codex/gpt-6.3-astra --max-calls 8 --live
```

Choose another arm with [`--robot`](../docs/robots.md#default-robot-descriptions). The [SO-101 setup](../examples/arms/) includes a passive pivot at each handle. All policies receive a prompt and proprioception. Add `--rgb` for camera observations.

[Reproduce the images](../docs/rendering.md#reproduce-the-task-images) · [Connect a policy](../docs/policies.md) · [Evaluation and paired scores](../docs/evaluation.md)
