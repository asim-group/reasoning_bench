# Evaluation guide

For tasks 05–20, use the [Panda lab guide](../tasks/lab/). It covers single-episode scoring, seven-joint commands, model calls, custom policies and the design loop. The paired interface below covers tasks 01–04.

Run the [quick start](../README.md) with Python 3.11 or 3.12. The CLI works as either `reasoning-bench` or `python -m reasoning_bench`. The built-in policies run locally without model downloads. Load trusted policies only.

## Agentic evaluation

Use the [API agent](agents.md) with `--models` to hold the task, cases, robot, prompt, observation mode and motion limits fixed across providers. Run `reasoning-bench transcript runs/compare/model-01` to inspect calls and results. Report the model identifier, camera setting, call limit and interface version from `agent.json` with the score. Scores from the separate Codex example below use different action batching.

### Codex CLI example

The [Astra harness](../examples/astra/) accepts short plans. Choose a task and leave `--track` at its default. The harness executes each plan, checks the outcome and requests a new one when needed.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
sh examples/astra/run.sh --task four-marbles --live
```

In the run files, `track` identifies the simulator action format. The Linked Mazes executor issues discrete pin moves. Both tray tasks use continuous control commands at 20 Hz. Balance executes a single probe or final placement per decision. Report the agent, sensor preprocessing and controller together when comparing results.

On [Four Marbles](../examples/astra/#four-marbles-with-two-so-101-arms), the worker picks up the tray and automatically switches to direct tilt. Astra sees RGB and measured state and chooses the tilt angles, timing and braking. To test the same task locally without a model call, use `--task four-marbles --policy precision`. The separate `--maze precision` flag selects a Marble Maze layout.

## Connect a policy

```bash
reasoning-bench list
reasoning-bench describe linked-mazes
reasoning-bench run --task linked-mazes --policy my_policy.py:Policy \
  --robot wx250s --rgb --split dev --name my-model-v1 --out runs/dev
reasoning-bench report runs/dev --json
reasoning-bench replay runs/dev
```

All tasks support Python and [JSON Lines policies](policies.md). Each policy receives the prompt, control instructions and observations. Use `--prompt "your wording"` or `--prompt-file goal.txt` to replace the language input. The physical scene and evaluator stay fixed. Scripted references ignore the wording.

| Split | Pairs per task | Episodes | Use |
| --- | ---: | ---: | --- |
| `smoke` | 1 | 2 | Check a policy on the first dev pair |
| `dev` | 10 | 20 | Develop the policy and choose prompts |
| `test` | 30 | 60 | Evaluate on separate seeds |
| `--seeds 7 11 42` | 3 | 6 | Example custom suite, separate from named scores |

Each task has 80 dev and test episodes per layout mode or difficulty level. Compare [Balance](../tasks/balance/) scores at the same `--level` and with the same feedback. Adding `--rgb` keeps the needle trace. Using `--camera-only` enables RGB and removes the trace. Marble Maze records `--maze classic` or `--maze precision` in the run, episode rows and summary. Earlier recordings without that field use classic. Report `camera_only` separately. On Marble Maze this changes the camera profile, removes numerical ball state, quantizes sensors and extends the agent pickup by 500 ms. Earlier recordings without `camera_only` use the default numerical feedback. Report layout mode and [Astra control interface](../examples/astra/marble/#direct-tilt) alongside scores. The generator and case order are public. Use the supplied observations only, reset memory at every episode and freeze model choices before test. Report stochastic runs with their sampling seeds. Local execution cannot authenticate a model or enforce a hidden evaluation.

### Runoff comparisons

Report [Runoff](../tasks/marble_maze/#runoff) separately from classic and precision. Keep the maze, ball selection, lighting and occlusion fixed across policies. The first two ball selections (`solid` and `shell`) repeat the precision route pairs with additional holes. The `paired` selection holds one route fixed within each pair and changes the rolling inertia. A seed determines the route and which member gets the shell. The evaluator writes each actual `construction` into the completed episode row. It is absent from policy observations and model requests. These comparisons reuse layouts. Avoid counting them as additional independent spatial examples.

## Scoring and reproducibility

**Score = 100 × pairs solved on both variants / pairs attempted.** Solving one partner of every pair yields 50% episode success and a pair score of zero. Compare like configurations across task version, split, robot hash, action track, visibility, layout mode, prompt and access to privileged state. Report the model and checkpoint alongside individual and paired success. Each [task guide](../tasks/) specifies its termination conditions.

For [Four Marbles](../tasks/four_marbles/), `seated` counts occupied pockets at the end and `best_seated` records the largest number occupied at once. The summary averages these counts across episodes as `mean_seated` and `mean_best_seated`. A run can reach four briefly and still fail. All four must stay seated together for 400 ms with both handles held and the tray raised. The budget is 1,200 actions or 60 simulated seconds per episode.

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
reasoning-bench run --task balance --level 4 --policy predict --live
reasoning-bench run --task four-marbles --policy precision --live
```

The Balance predictor estimates physical parameters from the needle trace. The WidowX RGB planner reads the visible mazes. The Marble Maze oracle has privileged access to the board layout. The [Four Marbles controller](../tasks/four_marbles/predict.py) uses public position, velocity and pocket measurements. The viewer shows how many pockets are currently occupied.

To exercise the [sample Python policy](../examples/python_policy.py) with camera input enabled, run the following command. The sample uses grid feedback and can fail. Replace its path and class name to test your own policy.

```bash
reasoning-bench run --task linked-mazes --policy examples/python_policy.py:Policy --rgb --live
```

The window shows the robot, the policy camera view, the current action, elapsed simulation time, episode progress and the number solved. During a slow external worker call, **Waiting for policy** means the viewer is processing window events while simulation time is paused. **Space** pauses or resumes simulation. **Esc** or closing the window continues the run headlessly. **Ctrl+C** in the terminal interrupts the run and leaves partial results.

Live mode requires a local desktop and OpenGL. The viewer targets real time and samples the actual simulation at 25 Hz. Slow inference or rendering can make playback slower. The spectator window alone never enables additional inputs for the policy. Use `--rgb` to request camera observations for a custom policy.

For a single SmolVLA attempt without the Marble Maze time limit, use the [untimed live example](../examples/smolvla/#watch-an-untimed-attempt). That unscored session ends when you close the window or the task reaches a physical outcome.

## Replay video

```bash
reasoning-bench run --task marble-maze --policy oracle --out runs/demo
reasoning-bench replay runs/demo --case mm-0000-A --video runs/marble.mp4
reasoning-bench run --task four-marbles --policy precision --out runs/four
reasoning-bench replay runs/four --case fm-0000-A --video runs/four.mp4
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

Tests verify physical limits, gravity, visual covers, policy adapters, scoring and replay. The [task registry](../reasoning_bench/protocol.py) specifies prompts and budgets. Use a new protocol identifier for changes to action semantics, suites or success conditions.
