# Scoring Linked Mazes v1

The unit of evaluation is a **pair**. Each pair changes a distant opening on the right board. A controller that always chooses the same left branch can get one variant right. To earn the pair, it must solve both.

## Protocol

Each board has seven columns and five rows, a 16 mm cell pitch, 2 mm walls and 12 mm wall height. The rigid bar has two 2.4 mm radius pins spaced 240 mm apart. A new simulation starts with both pins in column 0 and row 2. Both targets are in column 6 and row 2. Grid coordinates start at the bottom left.

The simulator runs at a 1 ms time step. Success requires **80 consecutive steps** with both pin centers within 1.5 mm of their own goals, both absolute translational velocity components below 5 mm/s and absolute yaw rate below 0.03 rad/s. One pin at goal or a transient crossing earns no credit. Excessive normal force above 20 N at any contact or penetration deeper than 0.5 mm is a failure. These thresholds apply to the simulation only.

### Discrete

`>` and `<` change the shared column. `U` and `D` raise and lower the left pin's row, while `u` and `d` change the right row. The controller converts the grid target to a midpoint and yaw, drives position servos over 240 ms, and allows up to 160 ms for settling. The pins move through physical contact with the walls. A blocked move costs one of 48 actions. The executor drives the bar back to its last reached configuration and signals a failed move. A failed return ends the episode.

The [reference planner](../tasks/linked_mazes/layout.py) uses breadth-first search in the joint grid graph. Each successful grid action costs one. A shortest route needs one shared backward step. Choosing the wrong first vertical move on the left is recoverable, with at least two extra actions. A shortest discrete path is not a continuous-time lower bound.

### Continuous

Send one normalized three-component command at 20 Hz for at most 25 simulated seconds. Motion against a wall requires the policy to back away. See [rate limits, contacts and stopping rules](control.md).

## Metrics

| Field | Definition |
| --- | --- |
| `score` | 100 times the number of pairs where A and B both passed, divided by the total number of pairs in the selected suite |
| `successes` | Individual episodes that passed, with denominator `episodes` |
| `families` | Pair score and episode counts grouped by possible reversal columns |
| `mean_sim_seconds` | Mean simulated duration across all episodes, including failures, excluding inference time |
| `mean_actions` | Mean number of valid actions sent to physics per episode, including blocked moves |
| `peak_force_n` | Largest observed normal force at any single contact in the run |
| `efficiency` | Discrete only. Each success earns shortest length divided by actions used. Failures earn zero. Take the mean over all episodes. |
| `optimal_successes` | Discrete episodes solved in the shortest number of commands |
| `first_left_optimal` | Count of episodes where the first successful left-pin vertical motion matched the optimal branch |
| `first_left_missing` | Count of episodes with no such motion. For a conditional rate, divide the correct count by episodes minus missing, leaving the rate undefined for zero decisions. |
| `blocked_actions` | Discrete attempts that did not reach the requested cell |
| `contact_steps` | Continuous command intervals with any contact |

## What to report

Keep both variants, all failures and the original order. Report the task protocol, split, track, observations, model and checkpoint, inference settings, policy randomness, prompt and pair score alongside episode success. Treat smoke as a subset of dev. Freeze model choices before using test. For a stochastic model, report repeated runs with the sampling seeds. The benchmark fixes the layouts, while each policy controls its own sampling.

The test layouts and order are public. Use the supplied observations only. Clear episode memory at reset, avoid looking up layouts by run order, and disclose any access to exact geometry or reference actions. This local runner executes trusted code and does not provide isolation or a hidden leaderboard.

- `oracle` searches the graph of both maps. The continuous oracle follows waypoints with measured feedback.
- `greedy` chooses the best strict decrease in the sum of two independent shortest distances, tries up first on a left-pin tie, and stops at a local minimum.
- `rgb-planner` uses known camera calibration and a brightness threshold to read the initial RGB image, then solves the inferred graph. It automatically enables RGB.

## Evidence and errors

`run.json` stores the prompt and its SHA-256 digest, instructions, versions, policy label, budget and ordered cases. Keep prompts and names safe to share. `episodes.jsonl` contains per-case actions, scene hashes and outcome details. `episodes.csv` is a compact table and `summary.json` contains the aggregate.

`report` checks suite completeness and recomputes metrics from recorded outcomes. `replay` reconstructs each scene, reapplies the logged actions, compares physical outcomes and checks the summary on full runs. Reproduce in the same software environment for exact equality. Replay cannot authenticate model identity, prove which observations the policy actually used or recover a rejected action. It never runs the model code.

A voluntary `stop` ends an unsolved trial. Invalid actions fail that episode before simulation advances and give the CLI exit code 1. A completed evaluation with genuine physical failures returns 0. Configuration errors, exceptions and worker timeouts abort evaluation with code 2. Incomplete runs cannot be scored. The runner refuses to overwrite a nonempty output directory.
