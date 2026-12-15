# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Tasks and splits](docs/suites.md) · [Scoring](docs/scoring.md)

Evaluate a robotics policy in MuJoCo using a language prompt, optional RGB observations and either discrete moves or continuous control. Run locally with a Python policy or connect a separate model process over JSON Lines. No API key, model download or cloud account is required for the built-in baselines.

## Task 01 · Linked Mazes

> Guide the orange and blue pins through their separate mazes to the two green goals. The pins are joined by a rigid bar. Keep both pins inside the walls and hold them still on their goals together.

![Two MuJoCo replays of the same left maze paired with different right mazes. The orange pin starts down in A and up in B.](docs/linked-mazes.gif)

**Watch the orange pin.** A wall near the blue pin's destination changes position between the two runs. That makes the shortest route for the orange pin start in opposite directions, even though its own maze is identical. Both pins must move backwards together before they can finish. The animation shows two discrete reference solutions.

Use `--occlusion partial` for two covered strips or `--occlusion hard` to hide the distant gate swap. Hard pairs share the same initial camera image. Custom policies receive RGB automatically when covers are enabled. The blind `probe` baseline learns from failed moves. The privileged oracle still sees the maps.

## Task 02 · Marble Maze

> Pick up the tray by its handle. Tilt it to roll the orange marble through the maze to the green target. Avoid the hole and hold the marble still on the target with the tray raised.

![G1 arm above the handle and the policy's overhead view of the tray](docs/marble-maze.png)

The gripper starts above the handle. Lower it, close the simulated latch, lift and tilt. MuJoCo simulates a free rolling sphere, walls and a through-hole. Each of the 40 pairs has a distant gate swap that changes which corridor leads to the goal. The continuous track accepts `[grip, lift, roll, pitch]` at 20 Hz. Run `reasoning-bench describe marble-maze` for units and directions.

## Quick start

Use Python 3.12. The smoke check runs without a display or GPU.

```bash
git clone https://github.com/asim-group/reasoning_bench.git
cd reasoning_bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video]'

reasoning-bench list
reasoning-bench describe linked-mazes
reasoning-bench run --policy oracle --split smoke --out runs/smoke
reasoning-bench replay runs/smoke
```

Expect **2/2 episodes, 1/1 pair and 100/100**. The oracle sees both maps and checks that the environment can be solved. Use `python -m reasoning_bench` in place of `reasoning-bench` for the same commands.

## Choose the robot

```bash
reasoning-bench robots
reasoning-bench run --task marble-maze --robot g1 --policy oracle --out runs/marble
reasoning-bench replay runs/marble --case mm-0000-A --video runs/marble.mp4
reasoning-bench run --task linked-mazes --robot taku --occlusion hard --policy probe
reasoning-bench run --urdf examples/cartesian.urdf --policy oracle
```

The default `carriage` provides a reference mechanism. `g1` and `taku` simulate fixed-base right arms. A damped IK solver drives joint servos through a constrained tool. The models use the original joint kinematics and limits with simplified geometry, inertias and actuators. Grasping uses a geometric latch. The benchmark excludes whole-body balance, fingertip friction and arm collisions. See [preset sources](linked_mazes/presets.py) and the [Unitree](third_party/unitree.LICENSE) and [Dyna](third_party/dyna.LICENSE) notices.

For your own serial arm use `--urdf robot.urdf --base-link base --ee-link tool --home=0,-0.5,0,1.2,0,0.2,0`. Set the moving joint values for that chain in metres and radians. Mesh assets are unnecessary. The example gantry has XY and yaw travel for Linked Mazes. Marble Maze requires a wrist that can lift and tilt.

## Evaluate your policy

Start with the included [Python adapter example](examples/python_policy.py) or launch the [external worker](examples/stdio_policy.py) in its own interpreter.

```bash
reasoning-bench run --policy examples/python_policy.py:Policy --split smoke
reasoning-bench run --policy 'exec:python -u examples/stdio_policy.py' --split smoke
```

Both examples exercise the interface. They can exhaust the budget. To plug in your own model, implement `act(obs)` and optionally `reset()` and `close()`. Load weights once in the constructor. Clear action queues and episode memory on reset. Use a file path or an importable module name.

```bash
reasoning-bench run --task linked-mazes --policy my_policy.py:Policy \
  --track continuous --rgb --split dev --name my-model-v1 --out runs/dev
reasoning-bench report runs/dev --json
reasoning-bench replay runs/dev
```

| Track | Policy returns | Budget | Feedback |
| --- | --- | --- | --- |
| `discrete` | One of `>`, `<`, `U`, `D`, `u`, `d` | 48 attempts | Grid state and previous move outcome |
| `continuous` | Three normalized target velocities for X, Y and yaw | 500 commands at 20 Hz | Measured pose and velocity |

Both tracks receive the prompt, control instructions, remaining budget and proprioception. Add `--rgb` for a 1056 × 352 overhead image each decision. Policies receive neither the seed nor the reference route. These two action formats apply to Linked Mazes. An arm policy also receives measured joint positions and velocities in `obs["robot"]`. A VLA that outputs raw joint targets needs an adapter to the [task action space](docs/control.md).

[Complete observation schema and JSON Lines protocol](docs/policies.md) · [Continuous control units and limits](docs/control.md)

## Choose the variations and prompt

| Split | Pairs | Episodes | Use |
| --- | ---: | ---: | --- |
| `smoke` | 1 | 2 | Check integration on the first dev pair |
| `dev` | 10 | 20 | Tune controllers and prompts |
| `test` | 30 | 60 | Evaluate a frozen policy on different reversal patterns |

The **80 distinct episodes** are deterministic. Dev and test share no reversal-column combination. Every pair contains A and B. [See the frozen split and its limits](docs/suites.md).

```bash
reasoning-bench run --policy rgb-planner --split test --out runs/vision
reasoning-bench run --policy my_policy.py:Policy --rgb --seeds 7 11 42 \
  --prompt "Bring both pins to rest on their green disks." --out runs/custom
```

Use `--prompt-file goal.txt` for longer instructions. The runner passes the exact wording as `obs["prompt"]`. Custom text changes the language input while the physical objective and evaluator stay fixed. Report custom prompts and custom seeds separately. The scripted baselines ignore wording.

## Score and replay

**Score = 100 × pairs solved on both variants / pairs attempted.** Solving only one member of every pair yields 50% episode success and a pair score of zero. Reports also include outcomes by reversal family, action counts, simulated time and contact diagnostics.

Each run saves `run.json`, `episodes.jsonl`, `episodes.csv` and `summary.json`. With no `--out`, runs use a fresh timestamped folder. Keep the four files together. Replay executes the logged actions without importing the policy. To record a specific episode from the quick start, run

```bash
reasoning-bench replay runs/smoke --case lm-0000-A --video runs/solution.mp4
```

RGB and video require an OpenGL context. On a headless Linux machine with working EGL, set `MUJOCO_GL=egl` before launching Python. For software rendering on Linux with Mesa installed, also set `LIBGL_ALWAYS_SOFTWARE=1`. The basic simulation and action replay work without rendering.

### Reference results on the public test split

| Baseline | Track | Input | Episodes solved | Pairs solved | Score |
| --- | --- | --- | ---: | ---: | ---: |
| [oracle](docs/baselines/oracle-test.json) | Discrete | Exact maps | 60/60 | 30/30 | 100 |
| [greedy](docs/baselines/greedy-test.json) | Discrete | Exact maps | 30/60 | 0/30 | 0 |
| [rgb-planner](docs/baselines/rgb-test.json) | Discrete | Calibrated overhead RGB | 60/60 | 30/30 | 100 |
| [oracle](docs/baselines/continuous-test.json) | Continuous | Exact maps and feedback control | 60/60 | 30/30 | 100 |

These are scripted checks of the simulator. The RGB planner can read the entire maze from one calibrated image and search the joint configuration space. The fixed camera and public generator make this a useful first task with a known solution. Compare learned policies within a track and observation setting. [Scoring rules, failure modes and reporting guidance](docs/scoring.md)

## Development

```bash
python -m pip install -e '.[dev,video]'
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

The [generator](linked_mazes/layout.py) constructs paired grids. The [fixture](linked_mazes/scene.py) builds the MuJoCo scene. The [runner](reasoning_bench/runner.py) passes observations to each policy and records the actions. Changes to suites, action semantics or thresholds should get a new protocol identifier so results stay comparable.
