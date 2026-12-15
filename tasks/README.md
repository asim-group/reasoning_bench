# Task directory

Each folder contains the task guide, generator, MuJoCo scene, control logic and visual examples. Open a guide for the observation format, action limits, variations and scoring rules.

| [01 · Linked Mazes](linked_mazes/) | [02 · Marble Maze](marble_maze/) | [03 · Blind Keys](blind_keys/) |
| --- | --- | --- |
| [![G1 guiding two linked followers](linked_mazes/studio.png)](linked_mazes/) | [![G1 tilting a tray with both hands](marble_maze/studio.png)](marble_maze/) | [![Panda pressing a spring-loaded key](blind_keys/studio.png)](blind_keys/) |
| `linked-mazes` | `marble-maze` | `blind-keys` |
| Discrete or continuous | Continuous | Discrete |
| Plan both paths together and infer hidden walls. | Control the rolling marble with both wrists. | Rank six identical keys by force or sound. |

The [rendering guide](../docs/rendering.md) shows how to reproduce the three studio images from recorded episodes.

The [shared runner](../reasoning_bench/) defines the [policy interface](../docs/policies.md), verifies action logs and reports [paired scores](../docs/evaluation.md). Each task has its own seeds, episode IDs and protocol version.
