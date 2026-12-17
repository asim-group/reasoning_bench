# Task 01 · Linked Mazes

> Guide the orange and blue pins through their separate mazes to the two green goals. The pins are joined by a rigid bar. Keep both pins inside the walls and hold them still on their goals together.

![Trossen WidowX 250 driving both pins through a rigid bridge](studio.png)

[WidowX 250 close-up](detail.png) · [Render the pictured arm](../../docs/rendering.md#reproduce-the-task-images) · [Watch the WidowX replay (MP4)](replay.mp4) · [Compare arms](../../docs/robots.md#compare-embodiments)

## Modalities and embodiment

| Setting | Evaluation setup |
| --- | --- |
| Default embodiment | Trossen WidowX 250 6DOF (`--robot wx250s`). One six-joint arm drives the rigid bar from its centre, moving both pins together. |
| Default URDF | [wx250s.urdf](../../reasoning_bench/assets/wx250s/wx250s.urdf) · `wx250s/base_link` to `wx250s/ee_arm_link`, with the [manufacturer meshes](../../reasoning_bench/assets/wx250s/). |
| Intended modalities | Language, overhead RGB (`--rgb`), tool pose and velocity, arm joint positions and velocities. Covered runs enable RGB automatically for custom policies. |
| Feedback | The discrete track adds exact grid state and whether the last move worked. Continuous control gives pose and velocity at 20 Hz. |
| Alternatives | [I2RT YAM or SO-101](../../examples/arms/), `--robot panda`, `--robot taku`, `--robot carriage` or a [custom chain](../../docs/robots.md#a-custom-arm). |

## What it tests

**Coupled spatial planning.** Watch the orange pin. Its maze stays the same across a pair, yet moving a gate on the blue board reverses the optimal first turn for orange. Both pins eventually need to backtrack. A policy must find a sequence of translations and rotations that clears both sets of walls. This is a concrete example of [configuration-space planning in LaValle, chapter 4](https://lavalle.pl/planning/ch4.pdf).

**Reasoning under occlusion.** With hard covers, the two initial views are identical. A blocked move can reveal a hidden wall. The policy can remember the result, revise its route and recover. This use of action and observation history follows the partial-observability framework of [Kaelbling, Littman and Cassandra (1998)](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).

**What the score can show.** Compare pair success and blocked moves across visibility settings. Under hard covers the first image alone cannot identify which of two opposite turns is optimal. The rigid bar and reported pose still locate both pins. Success therefore gives limited evidence about **object continuity** (following a continuous path) or **object permanence** (persisting while hidden). [Piloto et al. (2022)](https://doi.org/10.1038/s41562-022-01394-8) distinguish these concepts in controlled visual tests.

![Paired MuJoCo observations with the same left maze and opposite first turns](linked-mazes.gif)

The [generator](layout.py) produces 40 distinct pairs across five families of reversal points. The two test partners can be far apart in the episode order. The [suite guide](../../docs/suites.md) lists the families and route lengths.

## Visibility

The covers are fixed opaque plates above the moving bridge. Their placement is independent of the layout. They do not touch the pins. Custom policies receive overhead RGB automatically when covers are enabled.

| Setting | Observation |
| --- | --- |
| `--occlusion none` | Full view. The default. |
| `--occlusion partial` | Two strips interrupt the visible paths. |
| `--occlusion hard` | The distinguishing gates are hidden. With the WidowX, all 40 pairs had identical initial RGB and non-image observations on both control tracks. |

[Preview partial covers](partial.png)

![Hard condition showing a strip on the left and a cover around the right goal](hard.png)

With the hard covers, a policy can test a passage and use the motion outcome to revise its route. The oracle always has the maps. Use it to check physical reachability. Compare vision policies against the map-free `probe` baseline, which remembers failed moves and searches the remaining possibilities.

```bash
reasoning-bench run --task linked-mazes --policy rgb-planner --split smoke
reasoning-bench run --policy probe --robot carriage --occlusion hard --split test
reasoning-bench run --policy my_policy.py:Policy --robot wx250s --occlusion partial --split dev
```

## Actions and scoring

In **discrete** control, return `>` or `<` to move both pins horizontally. Use `U` or `D` for the orange pin and `u` or `d` for the blue pin. A blocked move costs one of 48 attempts. The executor retracts and sets `moved` to false if contact stays within limits. A force above 20 N or penetration deeper than 0.5 mm ends the episode immediately with `contact_limit`. The state is `[shared_column, orange_row, blue_row]`.

In **continuous** control, return normalized `[vx, vy, yaw_rate]` at 20 Hz for up to 25 simulated seconds. The policy must reverse away from a wall itself. See [control units](../../docs/control.md).

Success requires both pins to stay within 1.5 mm of their goals and below the speed limits for 80 ms. [Detailed scoring rules](../../docs/scoring.md) cover contact, efficiency and the first decision.

## Model evaluations

The [API agent](../../docs/agents.md) chooses one move from the current image and pin state, then sees whether the arm moved. With `--images on-demand`, the model decides when to request a frame.

```bash
reasoning-bench run --task linked-mazes --occlusion partial --live \
  --model openrouter/google/gemini-3.6-flash --images on-demand
```

[Run GPT-6.3 Astra](../../examples/astra/) on the default WidowX with `sh examples/astra/run.sh --live`. The model chooses short sequences of grid moves from the overhead camera and measured state. The executor discards the rest of the sequence after a blocked move and asks for a new plan. [Watch both episodes](../../examples/astra/replay.mp4).

[Watch SmolVLA and the RGB planner](../../examples/smolvla/recordings/linked/replay.mp4) on the same WidowX. The video shows the first collisions in slow motion, then a full 25-second attempt at normal speed. The [run guide](../../examples/smolvla/recordings/linked/) includes the adapters, recorded actions and live commands for both layouts.

## Scripted reference results

On the default WidowX 250, the [RGB planner](../../docs/baselines/linked-wx250s-rgb-test.json) solved 60/60 fully visible test episodes and 30/30 pairs with zero blocked moves. It reads the initial image with a calibrated camera and plans a discrete route.

```bash
reasoning-bench run --task linked-mazes --policy rgb-planner --split test
```

The following controls use `--robot carriage` with full visibility.

| Baseline | Track | Input | Episodes solved | Pairs solved | Score |
| --- | --- | --- | ---: | ---: | ---: |
| [oracle](../../docs/baselines/oracle-test.json) | Discrete | Exact maps | 60/60 | 30/30 | 100 |
| [greedy](../../docs/baselines/greedy-test.json) | Discrete | Exact maps | 30/60 | 0/30 | 0 |
| [rgb-planner](../../docs/baselines/rgb-test.json) | Discrete | Calibrated overhead RGB | 60/60 | 30/30 | 100 |
| [oracle](../../docs/baselines/continuous-test.json) | Continuous | Exact maps and feedback control | 60/60 | 30/30 | 100 |

On the same carriage with [hard covers](../../docs/baselines/linked-probe-hard-test.json), the blind `probe` policy completed 11/60 test episodes and 0/30 pairs. It receives only state and motion feedback and ignores visual data. A paired score requires success on both layouts.
