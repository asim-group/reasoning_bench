# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for tabletop manipulation with robot arms. Evaluate a vision-language-action model or robotics agent from a language prompt, save the actions and replay them without loading the model.

## [Tasks](tasks/)

| Task | Default embodiment | Default URDF | Policy inputs and reasoning |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) · `linked-mazes` | **Trossen WidowX 250** · one six-joint arm moves both pins through a rigid bar | [wx250s.urdf](reasoning_bench/assets/wx250s/wx250s.urdf) · `--robot wx250s` | RGB, tool pose and movement feedback for [planning two coupled paths](https://lavalle.pl/planning/ch4.pdf) and inferring hidden walls |
| 02 · [Marble Maze](tasks/marble_maze/) · `marble-maze` | **Two SO-101 followers** · five joints per arm, one passive pivot per handle | [so101.urdf](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | RGB, marble motion and wrist loads for [bimanual control](https://pubmed.ncbi.nlm.nih.gov/39143119/), gravity and braking |
| 03 · [Blind Keys](tasks/blind_keys/) · `blind-keys` | **Franka Panda** · one seven-joint arm with a pressing probe | [panda.urdf](reasoning_bench/assets/panda/panda.urdf) · `--robot panda` | Force, synthesized sound or both for [active touch](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00007/full), stiffness ranking and memory |

All policies receive a language prompt and proprioception. Add `--rgb` for camera images. On Blind Keys, select `--sensors touch`, `audio`, `both` or `none`. The [task guides](tasks/) explain each test, its limits and the supporting research.

Each task has **20 dev and 60 test episodes**. Each pair changes a detail that matters to the solution. A pair scores only when the policy solves both variants.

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

To [watch a policy live](docs/evaluation.md#watch-a-policy-live) on a desktop, run `reasoning-bench run --task linked-mazes --policy rgb-planner --live`. Press Space to pause or resume and Esc to hide the window.

The [Marble Maze physics check](tasks/marble_maze/README.md#check-the-marbles-motion) measures gravity, level drift and rolling speed at three fixed inclines.

Run GPT-6.3 Astra as a visual planner on [Linked Mazes](examples/astra/) or [Marble Maze](examples/astra/marble/). On Marble Maze, a feedback controller translates each planned move into commands for two SO-101 arms. [SmolVLA](examples/smolvla/) uses a separate adapter for joint predictions. Both examples include recorded actions for offline replay.

```bash
sh examples/astra/run.sh --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
```

The scripted smoke check runs headless. Expect **2/2 episodes and 1/1 pair**. [Connect your policy](docs/policies.md) with `--policy my_policy.py:Policy`, add `--rgb` for the camera and use `--split test` for a full evaluation. See [running and reporting](docs/evaluation.md) for prompts, video and result files.
