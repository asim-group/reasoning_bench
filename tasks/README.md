# Task directory

Each folder contains the task guide, generator, MuJoCo scene, control logic and visual examples. Open a guide for the observation format, action limits, variations and scoring rules.

| CLI task | Guide | Tracks | Main signal |
| --- | --- | --- | --- |
| `linked-mazes` | [01 · Linked Mazes](linked_mazes/) | Discrete, continuous | Spatial planning, overhead RGB, motion feedback |
| `marble-maze` | [02 · Marble Maze](marble_maze/) | Continuous | Coordinated wrist motion, ball velocity and gravity |
| `blind-keys` | [03 · Blind Keys](blind_keys/) | Discrete | Force traces and synthesized sound |

The [shared runner](../reasoning_bench/) defines the [policy interface](../docs/policies.md), verifies action logs and reports [paired scores](../docs/evaluation.md). Each task has its own seeds, episode IDs and protocol version.
