# Task directory

Each folder contains the task guide, generator, MuJoCo scene, control logic and visual examples. Open a guide for the observation format, action limits, variations and scoring rules.

| [01 · Linked Mazes](linked_mazes/) | [02 · Marble Maze](marble_maze/) | [03 · Blind Keys](blind_keys/) |
| --- | --- | --- |
| [![G1 guiding two linked followers](linked_mazes/studio.png)](linked_mazes/) | [![G1 tilting a tray with both hands](marble_maze/studio.png)](marble_maze/) | [![Panda pressing a spring-loaded key](blind_keys/studio.png)](blind_keys/) |
| `linked-mazes` | `marble-maze` | `blind-keys` |
| Default · G1 right arm (7 joints), one bar | Default · G1 fixed torso and two arms (2 × 7 joints), two handles | Default · Panda arm (7 joints), one probe |
| `--robot g1` · [g1.urdf](../reasoning_bench/assets/g1/g1.urdf) | `--robot g1` · [g1.urdf](../reasoning_bench/assets/g1/g1.urdf) | `--robot panda` · [panda.urdf](../reasoning_bench/assets/panda/panda.urdf) |
| RGB, tool pose, move feedback | RGB, marble state, wrist loads | Force, synthesized audio or both |
| Discrete or continuous | Continuous | Discrete |
| Plan both paths together and infer hidden walls. | Control the rolling marble with both wrists. | Rank six identical keys by force or sound. |

Each guide links the reasoning skills to published work and explains what a successful episode can establish. All tasks also receive the prompt and proprioception. Use `--rgb` for camera observations.

The [default URDFs](../docs/robots.md#default-robot-descriptions) are benchmark adaptations. The mazes also support [YAM, WidowX and SO-101](../examples/arms/) with manufacturer meshes. Use `--passive-pitch` for the two-handed SO-101 setup.

The [rendering guide](../docs/rendering.md) shows how to reproduce the three studio images from recorded episodes.

The [shared runner](../reasoning_bench/) defines the [policy interface](../docs/policies.md), verifies action logs and reports [paired scores](../docs/evaluation.md). Each task has its own seeds, episode IDs and protocol version.
