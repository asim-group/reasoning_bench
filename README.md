# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for vision-language-action models and robotics agents. Run your own policy from a language prompt, save the actions and replay them without loading the model.

## [Tasks](tasks/)

| Task | Default embodiment | Default URDF | Policy inputs and reasoning |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) · `linked-mazes` | Unitree G1 · **right arm only** (7 joints) moves both pins through a rigid bar | [g1.urdf](reasoning_bench/assets/g1/g1.urdf) · `--robot g1` | RGB, tool pose and movement feedback for [planning two coupled paths](https://lavalle.pl/planning/ch4.pdf) and inferring hidden walls |
| 02 · [Marble Maze](tasks/marble_maze/) · `marble-maze` | Unitree G1 · **two arms** (2 × 7 joints) on a fixed torso, one handle per wrist | [g1.urdf](reasoning_bench/assets/g1/g1.urdf) · `--robot g1` | RGB, marble motion and wrist loads for [bimanual control](https://pubmed.ncbi.nlm.nih.gov/39143119/), gravity and braking |
| 03 · [Blind Keys](tasks/blind_keys/) · `blind-keys` | Franka Panda · **one arm** (7 joints) with a pressing probe | [panda.urdf](reasoning_bench/assets/panda/panda.urdf) · `--robot panda` | Force, synthesized sound or both for [active touch](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00007/full), stiffness ranking and memory |

All policies receive a language prompt and proprioception. Add `--rgb` for camera images. On Blind Keys, select `--sensors touch`, `audio`, `both` or `none`. The [task guides](tasks/) explain each test, its limits and the supporting research.

Each task has **20 dev and 60 test episodes**. Each pair changes a detail that matters to the solution. A pair scores only when the policy solves both variants.

### Choosing a robot

Omit `--robot` to use the table defaults. The bundled [G1](reasoning_bench/assets/g1/) and [Panda](reasoning_bench/assets/panda/) URDFs are benchmark adaptations with simplified inertias and task-specific tools. All three tasks support `--robots g1 taku panda` for a comparison on identical cases, or [your own URDF](docs/robots.md#a-custom-arm).

Both mazes also support [manufacturer models and meshes](examples/arms/). Linked Mazes mounts one arm. Marble Maze mounts two copies.

| Arm and URDF | Linked Mazes | Marble Maze |
| --- | --- | --- |
| [I2RT YAM v1](reasoning_bench/assets/yam/yam.urdf) | `--robot yam` | `--robot yam` |
| [Trossen WidowX 250 6DOF](reasoning_bench/assets/wx250s/wx250s.urdf) | `--robot wx250s` | `--robot wx250s` |
| [SO-101 follower](reasoning_bench/assets/so101/so101.urdf) | `--robot so101` | `--robot so101 --passive-pitch` adds a free pivot at each handle |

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

[Try a pretrained VLA](examples/smolvla/) on two SO-101 arms or replay the recorded SmolVLA actions without downloading the weights.

The scripted smoke check runs headless. Expect **2/2 episodes and 1/1 pair**. [Connect your policy](docs/policies.md) with `--policy my_policy.py:Policy`, add `--rgb` for the camera and use `--split test` for a full evaluation. See [running and reporting](docs/evaluation.md) for prompts, video and result files.
