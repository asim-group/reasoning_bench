# Task directory

Each column shows the default tabletop setup and a close-up from the same simulated instant. Open a task for its prompt, variations, controls and scoring rules.

| [01 · Linked Mazes](linked_mazes/) | [02 · Marble Maze](marble_maze/) | [03 · Balance](balance/) |
| --- | --- | --- |
| [![Trossen WidowX arm guiding the bar across both mazes](linked_mazes/studio.png)](linked_mazes/) | [![Two yellow SO-101 arms holding opposite tray handles](marble_maze/studio.png)](marble_maze/) | [![Panda probing the balance](balance/studio.png)](balance/) |
| [Trossen WidowX 250](../reasoning_bench/assets/wx250s/wx250s.urdf) · 6 joints | [Two SO-101 followers](../reasoning_bench/assets/so101/so101.urdf) · 2 × 5 joints | [Franka Panda](../reasoning_bench/assets/panda/panda.urdf) · 7 joints |
| ![WidowX gripper moving the orange and blue pins together](linked_mazes/detail.png) | ![SO-101 grippers tilting the maze under the orange marble](marble_maze/detail.png) | ![The tilted beam, red needle and identical cubes](balance/detail.png) |
| RGB, tool pose, move feedback | RGB, marble state, wrist loads | Needle readings or RGB, gripper pose |
| Move the bar or one pin at a time. | Request single-cell rolls or set the tilt and duration after pickup. | Choose a cube and distance for each probe and the final placement. |
| Plan both paths together and infer hidden walls. | Brake in time to steer through [narrow side exits](marble_maze/#precision-turns). | Infer the hidden load and predict how the balance will settle. |

## Run the default arms

These commands use the [Astra agent](../examples/astra/) and require a signed-in Codex CLI.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
```

Choose another arm with [`--robot`](../docs/robots.md#default-robot-descriptions). The [SO-101 setup](../examples/arms/) includes a passive pivot at each handle. All policies receive a prompt and proprioception. Add `--rgb` for camera observations.

[Reproduce the images](../docs/rendering.md#reproduce-the-task-images) · [Connect a policy](../docs/policies.md) · [Evaluation and paired scores](../docs/evaluation.md)
