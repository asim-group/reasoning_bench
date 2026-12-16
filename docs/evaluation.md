# Evaluation guide

Run the [quick start](../README.md) with Python 3.11 or 3.12. The CLI works as either `reasoning-bench` or `python -m reasoning_bench`. The built-in policies run locally without model downloads. Load trusted policies only.

## Agentic evaluation

The [Astra harness](../examples/astra/) accepts short plans. Choose a task and leave `--track` at its default. The harness executes each plan, checks the outcome and requests a new one when needed.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task blind-keys --robot panda --sensors touch --live
sh examples/astra/run.sh --task blind-keys --robot panda --sensors audio --live --live-audio
sh examples/astra/run.sh --task blind-keys --robot panda --sensors both --live --live-audio
```

In the run files, `track` identifies the simulator action format. The Linked Mazes executor issues discrete pin moves. The Marble Maze executor generates continuous control commands at 20 Hz. The [Blind Keys executor](../examples/astra/blind_keys/) performs discrete presses. Report the agent, sensor preprocessing and controller together when comparing results.

## Connect a policy

```bash
reasoning-bench list
reasoning-bench describe linked-mazes
reasoning-bench run --task linked-mazes --policy my_policy.py:Policy \
  --robot wx250s --rgb --split dev --name my-model-v1 --out runs/dev
reasoning-bench report runs/dev --json
reasoning-bench replay runs/dev
```

All three tasks support Python and [JSON Lines policies](policies.md). Each policy receives the prompt, control instructions and observations. Use `--prompt "your wording"` or `--prompt-file goal.txt` to replace the language input. The physical scene and evaluator stay fixed. Scripted references ignore the wording.

| Split | Pairs per task | Episodes | Use |
| --- | ---: | ---: | --- |
| `smoke` | 1 | 2 | Check a policy on the first dev pair |
| `dev` | 10 | 20 | Develop the policy and choose prompts |
| `test` | 30 | 60 | Evaluate on disjoint families |
| `--seeds 7 11 42` | 3 | 6 | Example custom suite, separate from named scores |

Each task has 80 distinct dev and test episodes per layout mode. Marble Maze records `--maze classic` or `--maze precision` in the run, episode rows and summary. Earlier recordings without that field use classic. Report layout mode and [Astra control interface](../examples/astra/marble/#direct-tilt) alongside scores. The generator and case order are public. Use the supplied observations only, reset memory at every episode and freeze model choices before test. Report stochastic runs with their sampling seeds. Local execution cannot authenticate a model or enforce a hidden evaluation.

## Scoring and reproducibility

**Score = 100 × pairs solved on both variants / pairs attempted.** Solving one partner of every pair yields 50% episode success and a pair score of zero. Compare like configurations across task version, split, robot hash, action track, visibility, sensors, prompt and access to privileged state. Report the model and checkpoint alongside individual and paired success. Each [task guide](../tasks/) specifies its termination conditions.

Each run uses a new or empty folder. Without `--out` the path is `runs/<UTC timestamp>`.

| File | Contents |
| --- | --- |
| `run.json` | Protocol, ordered cases, prompt and hash, software versions, policy label, observation settings and normalized robot chain |
| `episodes.jsonl` | Actions, outcome, physical metrics and scene hash per episode |
| `episodes.csv` | Compact per-case table |
| `summary.json` | Overall and per-family metrics |

The runner saves normalized kinematics from a custom URDF. Review them, the prompt and the policy name before sharing. A rejected action fails the episode and returns CLI status 1. Configuration and execution errors return 2. A completed evaluation with genuine physical failures returns 0.

`report` checks the logs and recomputes metrics. A full `replay` re-simulates every accepted action, checks the outcomes and compares the saved summary. Keep the software environment and benchmark revision fixed for exact replay. A rejected action has no physical motion to replay.

Version 0.5.0 changes the [default maze arms](robots.md#default-robot-descriptions). Replay uses the robot saved in `run.json`. For recordings that use a retired setup, check out the original recording revision. When comparing scores, match `robot_sha256` across runs.

## Watch a policy live

From the repository root, activate your environment and choose a command. Each runs the two smoke episodes and writes to a new timestamped directory under `runs/`. The terminal prints the path and the final score.

```bash
source .venv/bin/activate
reasoning-bench run --task linked-mazes --policy rgb-planner --live
reasoning-bench run --task marble-maze --policy oracle --live
reasoning-bench run --task blind-keys --policy sense --sensors touch --live
```

The WidowX RGB planner reads the visible mazes. The SO-101 oracle has privileged access to the board layout. The Panda senses the normal force of each press. To exercise the [sample Python policy](../examples/python_policy.py) with camera input enabled, run the following command. The sample uses grid feedback and can fail. Replace its path and class name to test your own policy.

```bash
reasoning-bench run --task linked-mazes --policy examples/python_policy.py:Policy --rgb --live
```

The window shows the robot, the overhead scene, the current action, elapsed simulation time, episode progress and the number solved. During a slow external worker call, **Waiting for policy** means the viewer is processing window events while simulation time is paused. **Space** pauses or resumes simulation. **Esc** or closing the window continues the run headlessly. **Ctrl+C** in the terminal interrupts the run and leaves partial results.

Live mode requires a local desktop and OpenGL. The viewer targets real time and samples the actual simulation at 25 Hz. Slow inference or rendering can make playback slower. The spectator window alone never enables additional inputs for the policy. Use `--rgb` to request camera observations for a custom policy.

The viewer is silent by default. On Blind Keys with `--sensors audio` or `--sensors both`, add `--live-audio` to play each synthesized tone as the press finishes. This requires `afplay` on macOS or `aplay` on Linux. Muting the viewer leaves the sensor channel and [MP4 replay](#replay-video) unchanged.

For a single SmolVLA attempt without the Marble Maze time limit, use the [untimed live example](../examples/smolvla/#watch-an-untimed-attempt). That unscored session ends when you close the window or the task reaches a physical outcome.

## Replay video

```bash
reasoning-bench run --task marble-maze --policy oracle --out runs/demo
reasoning-bench replay runs/demo --case mm-0000-A --video runs/marble.mp4
```

The video option verifies one case and defaults to the first. RGB and video require OpenGL. For headless Linux with EGL, export `MUJOCO_GL=egl`. With Mesa software rendering also set `LIBGL_ALWAYS_SOFTWARE=1`. Simulation and action verification work without rendering.

See [studio rendering](rendering.md) for a ray-traced still or animation of a verified run.

## Development

```bash
python -m pip install -e '.[dev,video]'
python -m unittest discover -s tests -v
BENCH_RENDER=1 python -m unittest -v tests.test_render
ruff check .
ruff format --check .
```

Tests verify physical limits, gravity, sensor isolation, policy adapters, scoring and replay. The [task registry](../reasoning_bench/protocol.py) specifies prompts and budgets. Use a new protocol identifier for changes to action semantics, suites or success conditions.
