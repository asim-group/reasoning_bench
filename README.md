# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [LLM agents](docs/agents.md) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for **agentic robotics** with 20 tabletop tasks. The agent chooses skills from a language goal and sensor feedback. A controller executes the skills, and the agent can revise its plan after seeing the outcome.

Twelve [paired experiments](docs/research/campaign.md) test how a model uses physical feedback. In [Scale Transfer](tasks/lab/#scale-transfer), a Panda weighs a cube in its fingers and releases it onto a tilted beam. In [Flywheel](tasks/lab/#flywheel), a Panda must release a spinning disk early enough to coast to a narrow index. In [Bayonet](tasks/lab/#bayonet), the robot presses and turns a spring-loaded plug into one of two recesses. In [Reversing Rail](tasks/lab/#reversing-rail), a probe reveals which way a hidden drive moves a suspended load. In [Pendulum Dock](tasks/lab/#pendulum-dock), a Panda moves a cart and brakes its swinging load before release. In [Moving Catch](tasks/lab/#moving-catch), the robot releases a carriage and has to drop its brass stop into the moving cup. Two runs can produce identical images while the cup moves at different speeds. The experiments also cover alignment under occlusion, hidden loads and precision strikes. All twelve support direct joint control without IK suggestions, RGB without object coordinates and optional ray-traced cameras.

## [Tasks](tasks/)

| Task | Default embodiment | Default URDF | Policy inputs and reasoning |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) · `linked-mazes` | **Trossen WidowX 250** · one six-joint arm moves both pins through a rigid bar | [wx250s.urdf](reasoning_bench/assets/wx250s/wx250s.urdf) · `--robot wx250s` | RGB, tool pose and movement feedback for [planning two coupled paths](https://lavalle.pl/planning/ch4.pdf) and inferring hidden walls |
| 02 · [Marble Maze](tasks/marble_maze/) · `marble-maze` | **Two SO-101 followers** · five joints per arm, one passive pivot per handle | [so101.urdf](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | RGB, [optional marble tracking](tasks/marble_maze/#tracking-without-ball-coordinates) and wrist loads for [bimanual control](https://pubmed.ncbi.nlm.nih.gov/39143119/), gravity and braking |
| 03 · [Balance](tasks/balance/) · `balance` | **Franka Panda** · seven joints and two driven fingers lift matching weights | [Franka ROS panda.urdf](reasoning_bench/assets/panda/panda.urdf) · `--robot panda` | Needle motion or RGB for [active physical identification](https://arxiv.org/abs/2612.07122), object memory and predicting balance after a load moves |
| 04 · [Four Marbles](tasks/four_marbles/) · `four-marbles` | **Two SO-101 followers** · five joints per arm tilt one open tray | [so101.urdf](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | RGB, four positions and velocities, pocket occupancy and wrist loads for [controlling several objects together](https://erikdemaine.org/papers/Tilt_ALGOSENSORS2013/) and braking without dislodging seated marbles |
| 05–20 · [Panda manipulation lab](tasks/lab/) · 16 tasks | **Franka Panda** · contact-driven assembly, articulated fixtures and free objects | [panda.urdf](reasoning_bench/assets/panda/panda.urdf) · seven joints and a parallel gripper | Multi-view RGB, mechanism readings and joint feedback for load inference, stability, contact timing and spatial planning |

All policies receive a language prompt and proprioception. API agents also receive RGB by default. For other policies, add `--rgb` for camera images. The [task guides](tasks/) explain each test, its limits and the supporting research.

Tasks 01–04 each have **20 dev and 60 test episodes** per layout mode or difficulty level. A pair scores only when the policy solves both variants. In [Marble Maze Runoff](tasks/marble_maze/#runoff), drops punish overshooting a turn. Inertia pairs change how the marble rolls. [Escapement](tasks/marble_maze/#passive-gates) hides which way a spring-loaded gate will open. The robot can test it with the marble before committing to a side.

The [16 experimental tasks](tasks/lab/) each have three levels and score individual seeds. The [design loop](tasks/lab/#design-loop) generates load-bearing structures, tests policies and sends the simulated motion to a separate visual reviewer. [Watch Astra assemble five beams](tasks/lab/beam-50.mp4) or [inspect the level-3 joint trials](docs/baselines/lab/seed-2/).

### Choosing a robot

Omit `--robot` to use the pictured [task defaults](tasks/). To compare arms on identical cases, pass `--robots wx250s so101 panda` on either maze or Four Marbles. You can also [load your own URDF](docs/robots.md#a-custom-arm).

Linked Mazes mounts one arm. Marble Maze and Four Marbles mount two copies of the same arm. All three default setups use [manufacturer URDFs and meshes](examples/arms/). Command ten SO-101 joints without inverse kinematics on [Marble Maze](tasks/marble_maze/#direct-joint-control) or [Four Marbles](tasks/four_marbles/#direct-joint-control). [Watch a verified replay](tasks/marble_maze/servo.mp4).

| Arm and URDF | Linked Mazes | Marble Maze and Four Marbles |
| --- | --- | --- |
| [I2RT YAM v1](reasoning_bench/assets/yam/yam.urdf) | `--robot yam` | `--robot yam` |
| [Trossen WidowX 250 6DOF](reasoning_bench/assets/wx250s/wx250s.urdf) | `--robot wx250s` | `--robot wx250s` |
| [SO-101 follower](reasoning_bench/assets/so101/so101.urdf) | `--robot so101` | `--robot so101` includes a free pivot at each handle |

## Quick start

```bash
git clone https://github.com/asim-group/reasoning_bench.git
cd reasoning_bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video]'

reasoning-bench list
reasoning-bench robots
reasoning-bench check-physics
reasoning-bench check-physics --task balance
reasoning-bench run --task linked-mazes --policy oracle --out runs/linked
reasoning-bench run --task marble-maze --policy oracle --out runs/smoke
reasoning-bench replay runs/smoke
reasoning-bench run --task balance --level 4 --policy predict --out runs/balance
reasoning-bench run --task four-marbles --policy precision --out runs/four
reasoning-bench run --task span-bridge --level 3 --policy reference --out runs/bridge
```

The scripted smoke checks run locally. Expect **2/2 episodes and 1/1 pair** for each paired task and one solved episode for Span Bridge. The [Marble Maze physics check](tasks/marble_maze/README.md#check-the-marbles-motion) measures gravity, level drift and rolling speed at three fixed inclines.

## Run an agent live

Choose a model with vision and tool calling. The [API harness](docs/agents.md) sends the goal, public measurements and a camera frame, executes one tool call, then returns the measured result. A single `OPENROUTER_API_KEY` works across supported providers. API calls may incur charges.

```bash
reasoning-bench models
reasoning-bench run --task balance --level 1 --live \
  --model openrouter/anthropic/claude-sonnet-5.5

reasoning-bench run --task marble-maze --maze precision --live \
  --models openrouter/anthropic/claude-sonnet-5.5 openrouter/google/gemini-3.6-flash \
  --out runs/compare
reasoning-bench transcript runs/compare/model-01
```

See [key setup, direct APIs, model comparisons and robot tools](docs/agents.md). The default smoke split runs two episodes per model. The simulator pauses during inference.

### Astra through the Codex CLI

The [Astra harness](examples/astra/) runs the four paired tasks. All 20 tasks accept the signed-in CLI through `--model codex/gpt-6.3-astra`. Use [the shared interface](docs/agents.md) for cross-model comparisons. The agent moves the pins in Linked Mazes and chooses probes and placements on [Balance](tasks/balance/). On [Marble Maze](examples/astra/marble/) it can request single-cell rolls or set tilt and duration after pickup with `--direct-tilt`. [Four Marbles](tasks/four_marbles/) automatically uses direct tilt.

With the [Codex CLI signed in](examples/astra/#launch-the-live-evaluation), run a command from the repository root.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
sh examples/astra/run.sh --task four-marbles --live
reasoning-bench run --task twin-pin --level 3 --interface joints --model codex/gpt-6.3-astra --live
```

Both mazes support `--occlusion partial` and `--occlusion hard`. [Marble Maze](tasks/marble_maze/#visual-covers) also supports `--occlusion simple` and `--occlusion medium`. Press Space to pause or resume and Esc to hide the window. See the [policy API](docs/policies.md) to connect your own agent and the [evaluation guide](docs/evaluation.md) for prompts, splits, video and scoring.
