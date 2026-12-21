# Domino Fork · impacts and direct joint control

The [20-task review](../core20-001/) found its deepest contact overlap in Domino Fork. A falling endpoint briefly penetrated the tabletop by 1.31 mm. The new `--domino-profile impact-v1` separates the tile impacts from the softer fingertip contacts and couples the two Panda slides. Existing runs still use the original scene unless the profile is selected.

| Question | Observation |
| --- | --- |
| [Does the reference still work?](physics.md) | Both setups solved 24/24 scripted runs across four layouts. Maximum overlap fell from 1.437 to 0.405 mm. The reference motion also changed. |
| [What can the policy see?](optics.md) | In nine matched poses, top and side views showed 41 of 54 struck tiles with a legible two-pixel marker. Adding the front view raised this to 54. |
| [Does success require predicting a cascade?](shortcut.md) | Three color comparisons and a bank of six calibrated motions solved 16/16 selected boards at both steps. A rule that always swept left solved 1/8 extreme boards. |

## What Astra did

The goal at level 3 is to topple all six tiles on the teal side of each of three rows, keep the red branches upright and withdraw to at least 80 mm. The controller must keep the board solved for 250 ms with the hand unloaded. The agent has 12 commands and up to 12 requests. One request can send several commands.

Each run used `codex/gpt-6.3-astra` with `servo`, named Panda joints, rated speeds, the segmented palm and `--camera-only`. The agent received RGB, the prompt, proprioception, a local Jacobian and contact feedback. It chose seven absolute angles, an opening and a duration. IK initialized the robot. The model received no waypoint candidates, branch coordinates or tile counts. The episode files include object measurements for offline review.

| Level 3 run | Seeds | Solved | Recorded outcome | Requests | Verified input PNGs |
| --- | --- | ---: | --- | ---: | ---: |
| [Original, two views](../domino-astra-001/) | 2, 3 | 0/2 | 1 stop, 1 budget | 9 | 18 |
| [Impact, two views](../domino-impact-002/) | 2, 3, 5, 11 | 0/4 | 4 overloads | 10 | 20 |
| [Impact, three views](../domino-front-002/) | 2, 3, 5, 11 | 0/4 | 3 overloads, 1 budget | 14 | 42 |
| [Impact, three views with Cycles](../domino-cycles-002/) | 2, 3 | 0/2 | 1 overload, 1 budget | 4 | 12 |

Every completed attempt is included. An [earlier pilot](pilot.json) on the independent finger prototype timed out on a model request and has no score. The four matched MuJoCo starts had identical top and side PNGs with and without inspection. The added view comes with a short description of its axes. The two Cycles starts used the same scene, prompt and initial measurements as the corresponding MuJoCo inspection runs. These are individual attempts, insufficient to rank renderers.

| Seed 2 at reset, front view from the actual request | Same pose with Cycles |
| --- | --- |
| ![MuJoCo front camera at reset](../domino-front-002/domino-fork-0002/observation-0-2.png) | ![Cycles front camera at reset](../domino-cycles-002/domino-fork-0002/observation-0-2.png) |

| Before the third command on seed 2 | After seven commands on seed 11 |
| --- | --- |
| ![Fingers visible inside the front gap](../domino-front-002/domino-fork-0002/observation-2-2.png) | ![Two cascades completed on the right](../domino-impact-002/domino-fork-0011/observation-7-0.png) |

On seed 2 the front view showed the tool at 20.81 mm inside the gap. It pushed the correct first tile but hit the overload limit 90 ms after first contact in the stroke. On seed 11, the two-view agent toppled both right-hand targets, then overloaded while pushing left on the last row. In the Cycles trial on seed 2 the agent sent all twelve commands from the reset observation. It tipped 13 of the required 18 tiles. The policy can see the result of a command only when it requests another observation.

## Sensitivity to the physics step

The [offline check](replays.json) repeats each list of executed commands at four integration steps, with a fifth check for the two Cycles runs. It keeps the outer interval at 2 ms. Only the original episodes count toward the scores above. A replay ending in `plan_ended` ran out of recorded commands. It cannot predict the agent's next action. The benchmark stops on a summed arm normal force above 120 N or more than 75 N sustained for 8 ms.

**The same twelve commands changed the result on Cycles seed 2.** Both finest replays passed, while the three coarser runs exhausted the budget. The red rows remained upright. Seed 3 still overloaded at the finest step, on command 2 instead of command 11. These results make the impact profile experimental.

| Integration step | Seed 2 target tiles down | Seed 2 result | Seed 3 result |
| ---: | ---: | --- | --- |
| 0.5 ms, scored | 13/18 | Budget | Overload on command 11 |
| 0.25 ms | 14/18 | Budget | Commands exhausted before withdrawal |
| 0.125 ms | 16/18 | Budget | Overload on command 11 |
| 0.0625 ms | 18/18 | Success | Overload on command 7 |
| 0.03125 ms | 18/18 | Success | Overload on command 2 |

For example, the two-view run on seed 3 peaked at 158.6 N on the first tile at 0.5 ms. At 0.25, 0.125 and 0.0625 ms it reached 79.5, 107.8 and 91.1 N and exhausted the recorded commands without overloading. On seed 11 the first overload occurred on command 11 at 0.5 ms and command 3 at 0.125 ms. Smaller tile overlap and a stable scripted score do not establish peak-force accuracy. Validating that would require hardware measurements of pad compliance, tile rebound and cascade timing.

## Reproduce

See the [live commands](../../../../tasks/lab/#domino-fork-contact-and-camera-options). To replay the archived actions and repeat the sensitivity check from an installed checkout without model calls, run the following from the repository root.

```bash
base=docs/research/trials
for folder in domino-astra-001 domino-impact-002 domino-front-002 domino-cycles-002
do
  reasoning-bench replay "$base/$folder"
done
python -m tools.check_domino "$base/domino-astra-001" "$base/domino-impact-002" \
  "$base/domino-front-002" --steps 4 --out runs/domino-replays.json
python -m tools.check_domino "$base/domino-cycles-002" --steps 5 --out runs/domino-cycles.json
```

The diagnostic verifies the nominal trajectory, final state and physics against the recorded data before reporting refinements. Use the same MuJoCo version and platform for exact comparisons. The archive keeps the action logs, all input hashes and selected PNGs.
