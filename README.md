# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for **agentic robotics** with tabletop arms. The agent chooses skills from a language goal and sensor feedback. A controller executes the skills, and the agent can revise its plan after seeing the outcome.

## [Tasks](tasks/)

| Task | Default embodiment | Default URDF | Policy inputs and reasoning |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) · `linked-mazes` | **Trossen WidowX 250** · one six-joint arm moves both pins through a rigid bar | [wx250s.urdf](reasoning_bench/assets/wx250s/wx250s.urdf) · `--robot wx250s` | RGB, tool pose and movement feedback for [planning two coupled paths](https://lavalle.pl/planning/ch4.pdf) and inferring hidden walls |
| 02 · [Marble Maze](tasks/marble_maze/) · `marble-maze` | **Two SO-101 followers** · five joints per arm, one passive pivot per handle | [so101.urdf](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | RGB, marble motion and wrist loads for [bimanual control](https://pubmed.ncbi.nlm.nih.gov/39143119/), gravity and braking |
| 03 · [Blind Keys](tasks/blind_keys/) · `blind-keys` | **Franka Panda** · one seven-joint arm with a pressing probe | [panda.urdf](reasoning_bench/assets/panda/panda.urdf) · `--robot panda` | Force, synthesized sound or both for [active touch](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00007/full), stiffness ranking and memory |

All policies receive a language prompt and proprioception. Add `--rgb` for camera images. On Blind Keys, select `--sensors touch`, `audio`, `both` or `none`. The [task guides](tasks/) explain each test, its limits and the supporting research.

Each task has **20 dev and 60 test episodes** per layout mode. Each pair changes a detail that matters to the solution. A pair scores only when the policy solves both variants. [Marble Maze precision](tasks/marble_maze/#precision-turns) adds narrow side exits where the marble can overshoot.

### Choosing a robot

Omit `--robot` to use the pictured [task defaults](tasks/). To compare arms on identical cases, pass `--robots wx250s so101 panda` on either maze or `--robots panda taku` on any task. You can also [load your own URDF](docs/robots.md#a-custom-arm).

Both mazes use [manufacturer URDFs and meshes](examples/arms/) by default. Linked Mazes mounts one arm. Marble Maze mounts two copies. Blind Keys uses a [Panda adaptation](reasoning_bench/assets/panda/) with simplified inertias and a probe.

| Arm and URDF | Linked Mazes | Marble Maze |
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
reasoning-bench run --task linked-mazes --policy oracle --out runs/linked
reasoning-bench run --task marble-maze --policy oracle --out runs/smoke
reasoning-bench run --task blind-keys --policy sense --out runs/keys
reasoning-bench replay runs/smoke
```

The scripted smoke checks run locally. Expect **2/2 episodes and 1/1 pair** per task. The [Marble Maze physics check](tasks/marble_maze/README.md#check-the-marbles-motion) measures gravity, level drift and rolling speed at three fixed inclines.

## Run an agent live

The [Astra harness](examples/astra/) runs all three tasks. On Linked Mazes the agent moves the pins. On [Marble Maze](examples/astra/marble/) it can request single-cell rolls or set tilt and duration after pickup with `--direct-tilt`. On [Blind Keys](examples/astra/blind_keys/) it probes keys and chooses their order from touch, sound or both, with the camera disabled. The recorded Astra maze example uses classic layouts and single-cell rolls.

With the [Codex CLI signed in](examples/astra/#launch-the-live-evaluation), run a command from the repository root.

```bash
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task blind-keys --robot panda --sensors both --live --live-audio
```

Both mazes support `--occlusion partial` and `--occlusion hard`. [Marble Maze](tasks/marble_maze/#visual-covers) also supports `--occlusion simple` and `--occlusion medium`. Press Space to pause or resume and Esc to hide the window. See the [policy API](docs/policies.md) to connect your own agent and the [evaluation guide](docs/evaluation.md) for prompts, splits, video and scoring.
