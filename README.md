# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for vision-language-action models and robotics agents. Run your own policy from a language prompt, save the actions and replay them without loading the model.

## [Tasks](tasks/)

| Task | Intended modalities | Default embodiment and URDF | What the task tests |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) | Overhead RGB, tool pose and motion feedback | [Unitree G1](reasoning_bench/assets/g1/g1.urdf) · right arm, 7 joints | [Spatial planning](https://lavalle.pl/planning/ch4.pdf) for two linked pins, inferring hidden passages |
| 02 · [Marble Maze](tasks/marble_maze/) | Overhead RGB, ball state, wrist loads and proprioception | [Unitree G1](reasoning_bench/assets/g1/g1.urdf) · fixed torso, 2 × 7 joints | [Bimanual coordination](https://pubmed.ncbi.nlm.nih.gov/39143119/) and physical reasoning about gravity, momentum and braking |
| 03 · [Blind Keys](tasks/blind_keys/) | Contact force, synthesized sound or both | [Franka Panda](reasoning_bench/assets/panda/panda.urdf) · 7 joints and a probe | [Active touch](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00007/full), stiffness discrimination, memory and ordering |

All policies receive a language prompt and proprioception. Add `--rgb` for camera images. On Blind Keys, select `--sensors touch`, `audio`, `both` or `none`. The [task guides](tasks/) explain each test, its limits and the supporting research.

Each task has **20 dev and 60 test episodes**. Each pair changes a detail that matters to the solution. A pair scores only when the policy solves both variants.

Every task supports **G1, Taku and Franka Panda**, plus compatible URDF chains. Use `--robot panda` for one arm configuration or `--robots g1 taku panda` to compare all three on the same cases.

Both mazes also include [manufacturer URDFs and meshes for YAM, WidowX and SO-101](examples/arms/). Try `reasoning-bench run --task marble-maze --robot wx250s --policy oracle --live`. For your own arm, start with `reasoning-bench inspect-urdf robot.urdf`.

## Quick start

```bash
git clone https://github.com/asim-group/reasoning_bench.git
cd reasoning_bench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video]'

reasoning-bench list
reasoning-bench robots
reasoning-bench run --task marble-maze --policy oracle --out runs/smoke
reasoning-bench replay runs/smoke
```

To [watch a policy live](docs/evaluation.md#watch-a-policy-live) on a desktop, run `reasoning-bench run --task linked-mazes --policy rgb-planner --live`. Press Space to pause or resume and Esc to hide the window.

The scripted smoke check runs headless. Expect **2/2 episodes and 1/1 pair**. [Connect your policy](docs/policies.md) with `--policy my_policy.py:Policy`, add `--rgb` for the camera and use `--split test` for a full evaluation. See [running and reporting](docs/evaluation.md) for prompts, video and result files.
