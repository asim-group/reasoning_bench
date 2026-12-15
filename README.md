# Reasoning Bench

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for vision-language-action models and robotics agents. Run your own policy from a language prompt, save the actions and replay them without loading the model.

## [Tasks](tasks/)

| Task | What it tests | Default setup |
| --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) | Planning coupled motions under partial visibility | Discrete or continuous control |
| 02 · [Marble Maze](tasks/marble_maze/) | Two-handed pickup, tilt, momentum and braking | G1 humanoid, 20 Hz |
| 03 · [Blind Keys](tasks/blind_keys/) | Active sensing and memory | Touch, sound or both |

Each task has **20 dev and 60 test episodes**. Each pair changes a detail that matters to the solution. A pair scores only when the policy solves both variants.

Every task supports **G1, Taku and Franka Panda**, plus compatible URDF chains. Use `--robot panda` for one arm configuration or `--robots g1 taku panda` to compare all three on the same cases.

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

The scripted smoke check runs headless. Expect **2/2 episodes and 1/1 pair**. [Connect your policy](docs/policies.md) with `--policy my_policy.py:Policy`, add `--rgb` for the camera and use `--split test` for a full evaluation. See [running and reporting](docs/evaluation.md) for prompts, video and result files.
