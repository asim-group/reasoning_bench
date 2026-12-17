# GPT-6.3 Astra on Marble Maze

[Watch both episodes](replay.mp4) · [First prompt](recording/first-prompt.txt) · [Model decisions](recording/decisions.json) · [Continuous actions](recording/episodes.jsonl) · [Task and scoring](../../../tasks/marble_maze/)

**Astra chose the route. A scripted controller handled both arms.** Together they solved the two smoke layouts with the default SO-101 pair. This [agentic evaluation](../) covers one public pair. The 60 held-out test episodes remain unevaluated for this example.

| Layout | First roll | Calls | Control steps | Simulation | Time in model calls | Final error | Goal hold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Up | 3 | 188 | 9.372 s | 20.257 s | 2.23 mm | 400 ms |
| B | Right | 3 | 185 | 9.237 s | 20.628 s | 0.94 mm | 400 ms |

## Run live

Follow the [installation steps](../../../README.md#quick-start) and install the [Codex CLI](https://developers.openai.com/codex/cli/). Use an account with access to `gpt-6.3-astra`. From the repository root, run

```bash
codex login status
sh examples/astra/run.sh --task marble-maze --robot so101 --live
```

Add `--occlusion simple` for two covered cells, `--occlusion partial` for four, `--occlusion medium` for nine or `--occlusion hard` to hide the gates that distinguish every pair. [Compare the camera views](../../../tasks/marble_maze/#visual-covers). The agent still receives numeric marble position and velocity. The published run used the full view.

Each planning call sends an image, the task instructions, sensor measurements and skill history to OpenAI through your signed-in account. Usage depends on your plan. The recorded evaluation used Codex CLI 0.174.0 with medium reasoning effort. Fresh runs can differ.

The terminal shows each plan and current skill. **Waiting for policy** pauses simulation time while the model responds. The standard 600-step budget allows 30 simulated seconds per episode. Space pauses or resumes the viewer and Esc hides it. The video omits inference waits.

## Direct tilt

To evaluate control of the ball through the [narrow side exits](../../../tasks/marble_maze/#precision-turns), give Astra control of each tilt after scripted pickup.

```bash
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
```

The [worker](../tilt.py) takes one to three pulses per reply. For example, this pulse requests a 2.5° upward tilt and a 1° rightward tilt for 150 ms.

```json
{"moves":[{"roll_deg":-2.5,"pitch_deg":1,"ticks":3}]}
```

Angles are absolute targets in degrees from −8 to +8 on each axis. A pulse lasts 1–5 ticks of 50 ms. The batch runs for 50–750 ms before the next observation. Both grips stay engaged at a requested tray height of 64 mm. The controller converts angles to handle targets and the simulator runs IK, joint servos and physics. The agent chooses when to brake, correct an overshoot and hold the goal. It receives overhead RGB, numeric marble position and velocity, proprioception, wrist loads and up to 12 recent pulses with measured outcomes.

The launcher records these runs as `GPT-6.3-Astra-Direct-Tilt`. Expect more model calls than with one-cell moves. The `--maze` option selects geometry independently of the agent interface. Direct tilt also works on classic layouts. The published Astra scores and recordings above use classic layouts with one-cell moves.

## What Astra sees and sends with one-cell moves

The opening [text prompt](recording/first-prompt.txt) was identical on both layouts. The overhead images differed. Each image below matches the SHA-256 digest recorded at the first call. The wider arm view in the video is for the viewer only.

| A | B |
| --- | --- |
| ![Layout A overhead observation](recording/mm-0000-A.png) | ![Layout B overhead observation](recording/mm-0000-B.png) |
| `pick_up → up → up → up → right` | `pick_up → right → right → up → right` |

The benchmark runs the [worker](../worker.py) as a local process. They exchange one JSON request and reply per step over standard input and output. There is no ROS node, LeRobot connection or physical hardware in this loop.

1. **Planning.** The worker sends Astra a 640 × 640 overhead PNG, the prompt, grip states, wrist loads, wrist heights, tray pose and angular rates, numeric ball position and velocity, nearest cell, remaining budget and previous outcomes. The worker withholds episode identifiers, maze geometry, the solver and raw joint vectors. Astra selects up to five skills at once. Its first reply on A was `{"moves":["pick_up","up","up","up","right"]}`.
2. **Control.** The [feedback controller](../tray.py) closes both latches, lifts the tray and targets adjacent cell centres 36 mm apart. At 20 Hz it uses position error and marble velocity to tilt and brake. At step 19 on A, the first `up` produced `[1, 1, 0.4215, 0.4229, -0.6000]` after rounding. These are the two grip commands, two normalized wrist heights and common roll. The controller also holds the final target.
3. **Physics and feedback.** The [benchmark](../../../tasks/marble_maze/control.py) uses [inverse kinematics](../../../tasks/marble_maze/bimanual.py) and MuJoCo joint servos on two five-joint arms with passive handle pivots. Each control cycle advances up to 50 physics steps of 1 ms. A stall clears the plan and triggers a recentering attempt before the next image and planning call. Neither recorded run needed that recovery.

The score measures visual route selection with feedback control. We tuned the controller on these smoke layouts using scripted routes before calling Astra. The [offline tests](../../../tests/test_astra_marble.py) keep those routes separate from the worker. Numeric marble state, automatic pickup, braking and final stabilization are part of the controller. This run cannot establish learned joint control or image-only ball tracking.

## Verify offline

These Marble Maze recordings use v2 physics. For exact replay use the [0.8.0 checkout](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db) in a separate environment. New runs on main use v3 wrist compensation and contact parameters.

Replay the published actions in MuJoCo without any model calls.

```bash
source .venv/bin/activate
reasoning-bench report examples/astra/marble/recording
reasoning-bench replay examples/astra/marble/recording
```

For a new run, set `ASTRA_TRACE=1` before the launch command to print JSON events to stderr. The [decision log](recording/decisions.json) groups model replies under `episodes` and the controller's skill start times under `skills`. Step indices start at zero. The [episode log](recording/episodes.jsonl) contains each five-number action delivered to MuJoCo.
