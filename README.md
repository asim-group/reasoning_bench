<h1 align="center">
  <a href="docs/images/asim-reasoning-bench.webp">
    <picture>
      <source media="(max-width: 680px)" srcset="docs/images/asim-reasoning-bench-mobile.webp">
      <img src="docs/images/asim-reasoning-bench.webp" width="100%" alt="Asim Reasoning Bench — simulation views of all 20 robot tasks, listed in order below">
    </picture>
  </a>
</h1>

[![Benchmark checks](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml/badge.svg)](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) · [MIT](LICENSE) · [LLM agents](docs/agents.md) · [Policy API](docs/policies.md) · [Robots and URDFs](docs/robots.md) · [Evaluation](docs/evaluation.md)

A MuJoCo benchmark for **agentic robotics**. A policy receives a language goal and sensor feedback, acts, and can revise its plan as the scene changes.

## [20 core tasks](tasks/)

Use the `--task` identifier to run a task. To preview the goal and scoring rules for task 08, run `reasoning-bench describe twin-pin`. All policies receive a language prompt and proprioception. API agents also receive RGB by default. Other policies can request camera images with `--rgb`.

[Inspect the 20 camera views and physics checks](docs/research/trials/core20-001/). The report includes each task's integration steps, scripted outcomes and remaining visual limitations. It also compares two palm collision models on all 17 tasks that use a Panda by default. A [Domino Fork follow-up](docs/research/trials/domino-001/) investigates the largest contact overlap and tests direct joint control with a third camera.

### 01–04 · Paired tasks

Solve both variants of a pair to earn credit. Each layout mode or level has 20 development episodes and 60 test episodes.

| Task | `--task` | Default arms and URDF | What the policy must do |
| --- | --- | --- | --- |
| 01 · [Linked Mazes](tasks/linked_mazes/) | `linked-mazes` | One [Trossen WidowX 250](reasoning_bench/assets/wx250s/wx250s.urdf) · `--robot wx250s` | Use RGB and tool feedback to [plan two coupled paths](https://lavalle.pl/planning/ch4.pdf) and infer hidden walls. |
| 02 · [Marble Maze](tasks/marble_maze/) | `marble-maze` | Two [SO-101 followers](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | [Coordinate both arms](https://pubmed.ncbi.nlm.nih.gov/39143119/) to steer and brake using RGB, wrist loads and [optional marble tracking](tasks/marble_maze/#tracking-without-ball-coordinates). |
| 03 · [Balance](tasks/balance/) | `balance` | One [Franka Panda](reasoning_bench/assets/panda/panda.urdf) · `--robot panda` | [Infer hidden weights](https://arxiv.org/abs/2612.07122) from needle motion or RGB, remember each cube and choose a lever arm. |
| 04 · [Four Marbles](tasks/four_marbles/) | `four-marbles` | Two [SO-101 followers](reasoning_bench/assets/so101/so101.urdf) · `--robot so101` | Use RGB, motion and wrist feedback to [steer four marbles together](https://erikdemaine.org/papers/Tilt_ALGOSENSORS2013/) without dislodging seated ones. |

For harder Marble Maze trials, [Runoff](tasks/marble_maze/#runoff) adds drops at turns and varies rolling inertia. [Escapement](tasks/marble_maze/#passive-gates) lets the robot probe a spring-loaded gate with the marble before choosing a side.

### 05–20 · [Panda manipulation lab](tasks/lab/)

All 16 tasks use one seven-joint [Franka Panda](reasoning_bench/assets/panda/panda.urdf) with a parallel gripper. Each has three levels and scores individual episodes. Inputs include the goal, joint feedback, task measurements and optional multi-view RGB.

| Task | `--task` | What the policy must do |
| --- | --- | --- |
| 05 · [Span Bridge](tasks/lab/#span-bridge) | `span-bridge` | Select two piers of equal height so both carry the deck after release. |
| 06 · [Friction Lift](tasks/lab/#friction-lift) | `friction-lift` | Use a weak grasp to identify and deliver the light case. |
| 07 · [Cantilever](tasks/lab/#cantilever) | `cantilever` | Extend a stack beyond its base while keeping each layer stable. |
| 08 · [Twin Pin](tasks/lab/#twin-pin) | `twin-pin` | Match the tooth spacing to the socket and insert both pins fully. |
| 09 · [Pallet Cycle](tasks/lab/#pallet-cycle) | `pallet-cycle` | Reorder the front row using one empty rear bay. |
| 10 · [Crossbolt](tasks/lab/#crossbolt) | `crossbolt` | Clear the carriage path. Restore the bolts on levels 2 and 3. |
| 11 · [Abacus](tasks/lab/#abacus) | `abacus` | Move selected counters onto marks without shifting their neighbors. |
| 12 · [Index Wheel](tasks/lab/#index-wheel) | `index-wheel` | Turn an offset crank in stages until the pointer reaches its target. |
| 13 · [Rocker Bank](tasks/lab/#rocker-bank) | `rocker-bank` | Choose which end of each lever to press to raise the requested side. |
| 14 · [Spring Latch](tasks/lab/#spring-latch) | `spring-latch` | Compress a plunger and slide its tab under the keeper before release. |
| 15 · [Shuffleboard](tasks/lab/#shuffleboard) | `shuffleboard` | Time a push to stop at the target. On levels 2 and 3, probe friction with a spare slider. |
| 16 · [Impact Relay](tasks/lab/#relay-impact) | `relay-impact` | Strike one puck to move another under a cover without crossing the foul line. |
| 17 · [Offset Gates](tasks/lab/#elbow-route) | `elbow-route` | Push a tile through staggered openings in the right sequence. |
| 18 · [Sliding Rack](tasks/lab/#rack-sort) | `rack-sort` | Rearrange five tiles by pushing them into a single empty space. |
| 19 · [Slot Turn](tasks/lab/#slot-turn) | `slot-turn` | Rotate a skewed block against a fence and feed it through a narrow slot. |
| 20 · [Domino Fork](tasks/lab/#domino-fork) | `domino-fork` | Topple the requested branches while keeping the others upright. |

[Watch Astra assemble five beams](tasks/lab/beam-50.mp4) · [Inspect level 3 joint trials](docs/baselines/lab/seed-2/) · [Generate a task](tasks/lab/#design-loop)

### Additional experiments

The [12 paired experiments](docs/research/campaign.md) are tracked separately from the core 20. They support direct joint control without IK suggestions, RGB without object coordinates and optional ray-traced cameras. Try [Scale Transfer](tasks/lab/#scale-transfer) for weighing a cube in the gripper or [Flywheel](tasks/lab/#flywheel) for timing a release under hidden inertia.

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
