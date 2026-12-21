# Camera and physics checks for all 20 tasks

All **84 scripted rollouts** finished successfully with zero MuJoCo dynamics warnings. The initial audit caught a finger dragging on the Index Wheel crank. A [2 mm change to the lift path](index-wheel.md) reduced peak withdrawal load from 45.89 to 0.36 N on the 1 ms check. The table shows the rerun after this correction. Passing a task at two resolutions does not establish that its forces, timing or appearance match a real robot.

Each linked image is an unmodified policy observation at reset. For paired tasks the image shows variant A. The middle columns give solved episode counts at **normal / half** integration steps. Tasks 01–04 have two cases each. Tasks 05–20 have one case each. A dash means that the task's default arm has no Panda palm.

| Task and reset RGB | Step in ms | Default | Segmented palm | Remaining issue in the camera view |
| --- | ---: | ---: | ---: | --- |
| 01 · [Linked Mazes](linked-mazes.png) | 1 / 0.5 | 2 / 2 | — | The bar covers part of the left goal at reset. |
| 02 · [Marble Maze](marble-maze.png) | 1 / 0.5 | 2 / 2 | — | The vertical view gives little information about the depth of the red pit. |
| 03 · [Balance](balance.png) | 2 / 1 | 2 / 2 | 2 / 2 | The dial ticks cover only a few pixels. Check angle readings in a closer view. |
| 04 · [Four Marbles](four-marbles.png) | 1 / 0.5 | 2 / 2 | — | The four balls cast contact shadows. Pocket depth is still difficult to estimate. |
| 05 · [Span Bridge](span-bridge.png) | 2 / 1 | 1 / 1 | 1 / 1 | A side view would show the small differences in pier height. |
| 06 · [Friction Lift](friction-lift.png) | 2 / 1 | 1 / 1 | 1 / 1 | The first millimeters of lift are hard to see from above. |
| 07 · [Cantilever](cantilever.png) | 2 / 1 | 1 / 1 | 1 / 1 | The pedestal hides the contact area under each overhanging bar. |
| 08 · [Twin Pin](twin-pin.png) | 1 / 0.5 | 1 / 1 | 1 / 1 | The camera shows the spacing marks and hides the teeth under the blocks. |
| 09 · [Pallet Cycle](pallet-cycle.png) | 2 / 1 | 1 / 1 | 1 / 1 | Occupied bays leave a very narrow colored border around each block. |
| 10 · [Crossbolt](crossbolt.png) | 2 / 1 | 1 / 1 | 1 / 1 | The bolt tips blend into the carriage rails at the crossing. |
| 11 · [Abacus](abacus.png) | 2 / 1 | 1 / 1 | 1 / 1 | Small brass dots have low contrast against the metal backing. |
| 12 · [Index Wheel](index-wheel.png) | 2 / 1 | 1 / 1 | 1 / 1 | The fixed target and moving pointer both have teal tips. |
| 13 · [Rocker Bank](rocker-bank.png) | 2 / 1 | 1 / 1 | 1 / 1 | The height of each lever end is hard to judge from above. |
| 14 · [Spring Latch](spring-latch.png) | 2 / 1 | 1 / 1 | 1 / 1 | The plunger pads hide the clearance between the metal ears and the keepers. |
| 15 · [Shuffleboard](shuffleboard.png) | 2 / 1 | 1 / 1 | 1 / 1 | The lane ticks are unnumbered. Travel estimates need a scale reference. |
| 16 · [Impact Relay](relay-impact.png) | 0.5 / 0.25 | 1 / 1 | 1 / 1 | The tinted cover reduces contrast at the red line beside the blue puck. |
| 17 · [Offset Gates](elbow-route.png) | 0.5 / 0.25 | 1 / 1 | 1 / 1 | The painted stations can resemble raised obstacles. |
| 18 · [Sliding Rack](rack-sort.png) | 0.5 / 0.25 | 1 / 1 | 1 / 1 | The red tile blends into the red bay when aligned. |
| 19 · [Slot Turn](slot-turn.png) | 0.5 / 0.25 | 1 / 1 | 1 / 1 | The dark channel entrance hides the clearance at the slot. |
| 20 · [Domino Fork](domino-fork.png) | 2 / 1 | 1 / 1 | 1 / 1 | The shallow view of each upright face makes tilt hard to estimate. |

## What the camera shows

The two mazes use a single overhead shadow close to each wall. Balance removes the mirror reflection from the worktop. Four Marbles has a lower light angle to keep the ball shadows visible and a darker finish in the four recesses. The Panda lab uses a softer contact shadow and weaker glare. Filtering acts only on light attenuation. These changes apply to the standard views captured here. Dedicated experimental cameras, including the Marble Maze panel and the covered Spring Latch rig, use their existing lighting.

| Scene | Previous view | Current view |
| --- | --- | --- |
| Linked Mazes | ![Offset shadows beside maze rails](linked-mazes-before.png) | ![A single edge on each rail](linked-mazes.png) |
| Balance | ![Ruler reflected on the worktop](balance-before.png) | ![Ruler visible on the beam](balance.png) |
| Four Marbles | ![Bright inserts in the corners](four-marbles-before.png) | ![Four darker inserts and ball shadows](four-marbles.png) |
| Shuffleboard | ![Banded shadows around pucks](shuffleboard-before.png) | ![Softer puck shadows](shuffleboard.png) |

## What was measured

* **[Paired tasks](pairs.json)** used both variants of smoke seed 0. The WidowX 250, dual SO-101 and Panda ran the privileged Linked Mazes, classic Marble Maze and level 1 Balance controllers respectively. Four Marbles used dual SO-101 arms with a feedback controller reading public ball positions and velocities. Halving the physics step preserved the controller cadence. The Four Marbles controller needed 201 and 199 actions initially, then 202 and 204.
* **[Manipulation lab](lab.json)** used level 3, seed 2. A privileged reference generated 326 joint commands across 16 tasks. Each task replayed its frozen commands at both resolutions and on both palms. Checks cover hand contact, release, velocity ratings, external force injection, contact penetration and available support loads. The deepest penetration was 1.31 mm on Domino Fork. Peak joint speed reached 60.5% of the rated limit.
* **[Panda contact model](../palm-001/)** changes only the palm collider. Balance and all 16 lab tasks ran with both profiles. The other three paired tasks use different hands. All 24 default episodes succeeded at each step. The 18 episodes with the optional palm also succeeded at each step.
* **Numerical limits.** On Balance A the mat load peaked at 13.12 N at 2 ms and 13.03 N at 1 ms. Sampling the second run only at controller updates missed the first impact peak and reported 8.48 N. The full 20 ms means peaked at 4.14 and 4.09 N. Read the integration samples when comparing impulses.

The simulation used MuJoCo 3.14.0 with gravity (0, 0, −9.81) m/s². With commands held fixed, the recorded dynamics matched before and after relighting. The later Index Wheel correction changed only the three lift targets in its joint plan. The controllers did not use the images to act. A separate RGB planner solved both Linked Mazes smoke cases with zero blocked moves. The local OpenGL backend warned about limited depth buffer precision. The image review covers one starting view per task. It does not measure optical error against a real camera, cover every seed or evaluate a language model across all 20.

## Reproduce

From an installed checkout with a working MuJoCo OpenGL backend, run the two audits into a fresh directory. Each writes one JSON file and a PNG per task. Camera hashes may vary with the graphics driver.

```bash
python -m tools.check_core_pairs --out runs/core20
python -m tools.check_core_lab --out runs/core20
reasoning-bench run --task linked-mazes --policy rgb-planner --out runs/core20-rgb
```

To inspect one Panda replay in the live viewer, run

```bash
reasoning-bench run --task twin-pin --seeds 2 --level 3 --interface joints \
  --policy reference --palm-profile segmented-v1 --live --out runs/twin-pin-palm
reasoning-bench replay runs/twin-pin-palm
```
