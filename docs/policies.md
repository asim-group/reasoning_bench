# Run your own policy

For tasks 05–20, use the [Panda lab guide](../tasks/lab/). It covers single-episode scoring, seven-joint commands, model calls, custom policies and the design loop. The paired interface below covers tasks 01–04.

## Agentic harness

Use [the API agent](agents.md) to compare models on the same tools. `--model PROVIDER/MODEL` enables `--policy agent` and sends one observation per decision. Each reply selects one robot operation. The controller expands it into ordinary simulator actions, which can be replayed offline. See [the tool definitions](../reasoning_bench/robot_tools.py) and [the observation loop](../reasoning_bench/agent.py).

### Astra example using the Codex CLI

The [Astra worker](../examples/astra/worker.py) passes a camera frame, measured state and recent outcomes to the planner. The maze interfaces accept up to five moves per call and cancel remaining moves after a blockage. The direct tilt interface executes up to three tilt pulses before requesting the next decision. Four Marbles selects it automatically. Marble Maze enables it with `--direct-tilt`.

| Task | Example planner reply | Execution |
| --- | --- | --- |
| [Linked Mazes](../examples/astra/) | `{"moves":["orange_up","both_right"]}` | The worker issues one pin move at a time. |
| [Marble Maze](../examples/astra/marble/) | `{"moves":["pick_up","up","right"]}` | The [controller](../examples/astra/tray.py) translates skills into five motor commands at 20 Hz. |
| [Marble Maze with direct tilt](../examples/astra/marble/#direct-tilt) | `{"moves":[{"roll_deg":-2.5,"pitch_deg":1,"ticks":3}]}` | The [worker](../examples/astra/tilt.py) holds each tilt target for 1–5 ticks of 50 ms. The agent controls braking and stabilization. |
| [Balance](../tasks/balance/) | `{"moves":[{"operation":"probe","cube":1,"distance_mm":90}]}` | The [worker](../examples/astra/balance.py) executes one test and returns its result before the next decision. |
| [Four Marbles](../examples/astra/#four-marbles-with-two-so-101-arms) | `{"moves":[{"roll_deg":1,"pitch_deg":-0.5,"ticks":2}]}` | The [worker](../examples/astra/tilt.py) picks up the tray, applies the requested tilt for 100 ms and returns the motion of all four balls. |

The simulator receives the executor's actions through the API below. The `track` field identifies their format. Leave it at the task default for the agentic harness.

## Simulator API

After installing the project, run either Linked Mazes example from the repository root.
Both use the same controller on the two episodes in the smoke split.

```sh
reasoning-bench run --policy examples/python_policy.py:Policy --split smoke
reasoning-bench run --policy 'exec:python -u examples/stdio_policy.py' --split smoke
```

For Linked Mazes, choose `--track discrete` (the default) for grid moves or
`--track continuous` for direct velocity control. Add `--out path/to/run`
to select an empty output directory. By default the runner timestamps each run.

The [Python example](../examples/python_policy.py) tries a different direction
when it revisits a state. The [external example](../examples/stdio_policy.py)
wraps it in a persistent process. Their purpose is to check integration.
On the continuous track they only request a constant positive X velocity.

## Python

Pass `package.module:name` for an importable module or `path/to/file.py:name`
for a standalone file. Install dependencies in the benchmark environment.
A function accepts one observation dictionary and returns one action.
For example, save this as `my_policy.py` and use `--policy my_policy.py:choose`.

```python
def choose(obs):
    if obs["track"] == "continuous":
        return [0.2, 0.0, 0.0]
    return "U" if obs["moved"] is False else ">"
```

For a model that keeps memory, expose a class with a zero-argument constructor
and an `act(obs)` method. The runner constructs one instance per evaluation.
Load weights in the constructor, clear episode memory in the optional `reset()`
hook before **every** episode, and release resources in the optional `close()`
hook at the end. Python calls run synchronously in the evaluator process.

## Observation and action contract

All tasks receive `task`, `track`, `prompt`, `instructions`, `step`, `remaining` and `proprio`. With `--rgb`, Python receives an H × W × 3 uint8 array and workers receive a base64 PNG. The task determines the other fields and action dimensions. Start by running `reasoning-bench describe TASK`.

| Task | Policy returns | Extra observations |
| --- | --- | --- |
| [Linked Mazes](../tasks/linked_mazes/) | A grid move or three rates | Discrete state and outcome, optional robot joints |
| [Marble Maze](../tasks/marble_maze/) | Two grip commands, two hand lifts and roll | Optional marble state, grip states, wrist loads and optional robot joints |
| [Balance](../tasks/balance/) | A string such as `"probe 0 80"` or `"place 2 80"` | Probe budget, legal distances, scheduled reference position, optional needle trace and robot joints |
| [Four Marbles](../tasks/four_marbles/) | Two grip commands, two hand lifts and roll | Four positions and velocities, pocket centres, occupancy flags, grip states, wrist loads and optional robot joints |

When available, `obs["robot"]` contains `name`, `joint_names`, measured `qpos` and `qvel` in SI units. All tasks accept `"stop"`.

## Keyhole Track and Inertial Trim

The [Panda experiments](../tasks/lab/) accept a nine-number vector containing seven absolute joint angles in radians, jaw opening in mm and duration in ms. The Python callback receives `task`, `prompt`, `remaining`, `joints`, `tip_mm`, `opening_mm` and `pad_history`. Servo control includes a local Jacobian. Joints mode supplies `waypoint_library` with `waypoint_xyz_mm` calibration points. The `--camera-only` switch removes object measurements and retains proprioception and contact feedback.

For [Keyhole Track](../examples/keyhole_track.py), `rgb` is overhead, `rgb_side` is oblique and `rgb_detail` faces the underside from the front. The scripted example estimates obstacle placement from the first front image. Gate forces, impulse and crossings appear only in the evaluator's post-episode `passage` field.

For the [enclosed key](../examples/feel_key.py), seeds 160–175 require `--camera-only`. The only camera field is `rgb_side`. The `key-encoders-v1` profile rounds arm encoders to 0.0001 rad and velocities to 0.0001 rad/s. Tool pose and Jacobian are computed from these rounded angles. Aperture uses 0.1 mm, finger forces 0.01 N and impulses 0.001 N s. The same resolution applies to the model’s action history. The evaluator preserves higher precision in its logs.

Seeds 192–207 and 224–239 repeat the enclosed geometry with the same `--camera-only` requirement. The `key-transient-v1` profile adds `transient_downward_n` to each `pad_history` entry. It gives simultaneous left and right mean forces from the 10 ms interval of greatest absolute difference during the command, including settling. A difference below 0.5 N yields `[0, 0]`. A brush against the roof, a gate or any other disturbance may register. The second range adds a compliant linkage between the finger slides and firmer stops. Keep the two conditions separate.

For [Inertial Trim](../examples/inertial_trim.py), `rgb` and `rgb_side` show transport. Seeds 24 and above add `rgb_detail` for alignment with the bearings. The signed `moment_y_nm` in the finger readings helps estimate the change in load after a stroke. Internal travel and bearing reactions are recorded in `rail_trace` and `support_loads` after evaluation.

## Offset Socket

The [Offset Socket experiment](../tasks/lab/#offset-socket) supplies three 512 × 512 RGB images when cameras are enabled. Python policies receive NumPy arrays. External workers receive one base64 PNG string per field.

| Key | Current view |
| --- | --- |
| `rgb` | Overhead, with the receiving fixture toward the top |
| `rgb_side` | Looking along −X, increasing Y to the right |
| `rgb_detail` | Looking along +Y, increasing X to the right |

With `--camera-only`, the policy still receives the task prompt, joint feedback, tool pose and simulated pad readings. The carrier pose is withheld. On screened level 3 trials, retain the low and high observations across calls. The [example policy](../examples/offset_socket.py) demonstrates this in `joints` mode. The `servo` interface accepts the same nine-number actions without providing a waypoint library.

## Marble Maze camera feedback

`--camera-only` includes overhead RGB and removes the `marble` field. Python policies receive the latest `rgb` and a list `rgb_history` with the previous two images when available. External workers receive each image as a base64 PNG. The ordered `frame_times_ms` includes the current `time_ms` as its last entry. A reset supplies one image at 0 ms. After a ten-tick tilt from 1800 ms the model receives frames at 2200, 2250 and 2300 ms. Repeating a camera request at the same instant creates no new exposure.

Wrist heights and tray height use 0.5 mm increments, angles 0.001 rad, angular rates 0.01 rad/s and wrist loads 0.05 N. Joint angles use 0.002 rad increments around the nominal level carrying pose and joint rates use 0.02 rad/s. These are simulated sensor resolutions. Contact and load readings can still carry physical information about the ball.

A [Python policy](../examples/see_marble.py) controls all five channels at 20 Hz. The [model interface](agents.md) provides one pickup operation including 500 ms for the arms to settle, followed by absolute tilt targets lasting 1–10 ticks. This uses the same 600-tick budget. The [Astra worker](../examples/astra/) has its own pickup and batching rules.

### Direct SO-101 joints

On Marble Maze use `--track servo --camera-only --robot so101`. Return 12 numbers every 50 ms, ordered as `[left_grip, right_grip, *left_increments, *right_increments]`. Grip values are in [−1, 1]. Positive engages a coupling, zero maintains its state and negative disengages it. Both must engage before any joint motion. Releasing either after pickup ends the attempt.

Each arm has five increments in `robot.joint_names` order, from shoulder pan through wrist roll. Each increment adds up to ±0.05 **radians** to the previous commanded `robot.target_rad`. Zero holds the target. MuJoCo receives 50 interpolated setpoints per tick. The two 6 × 5 matrices in `robot.pad_jacobian` map encoder increments to local changes in world position (mm) and rotation (rad). They use the same quantized joint readings as the policy, with counts relative to home. They provide no goal pose or motor targets for the next action.

The [fixture](../tasks/marble_maze/servo.py) checks joint travel, pad alignment, handle loads, tray clearance and speed every millisecond. Keep the centre within 15 mm horizontally and 72 mm above rest. Limit slope to 0.15 rad, yaw to 0.05 rad, horizontal speed to 0.20 m/s, vertical speed to 0.15 m/s and angular speed to 1.5 rad/s. Each motor has a 1.5 N·m effort budget including gravity compensation. The limits of 4 N and 0.18 N·m per handle apply to full force and moment. The default wrist sensor reports only the vertical force. These are simulation protocol limits. The [example controller](../examples/servo_marble.py) demonstrates smooth pickup and braking using images.

With `--wrist-sensors`, `robot.midpoint_mm` is the gripping points' midpoint relative to home, calculated from quantized arm encoders and rounded to 0.5 mm. `robot.handle_wrenches` gives two rows, left then right, of forces and moments applied to the handles in world axes `[Fx, Fy, Fz, Mx, My, Mz]`. Values average the last 10 ms and round to 0.05 N and 0.002 N·m. The limits still use instantaneous loads. With `--support contact` the starting support comes from rail contact and friction. The same grip commands and limits apply.

## Four Marbles

The [direct SO-101 interface](../tasks/four_marbles/#direct-joint-control) uses `--interface servo --camera-only`. The [RGB example](../examples/four_servo.py) estimates motion from the image stream and sends ten joint increments plus two grips. The following five-value interface applies to the default continuous track.

Use `reasoning-bench run --task four-marbles --policy my_controller.py:Policy --rgb --live` with a Python policy. The direct simulator API expects one five-value command at 20 Hz. A custom policy controls pickup, tilt, braking and the final hold.

| Key | Measurement |
| --- | --- |
| `marbles` | Four `[x, y, vx, vy]` rows in tray coordinates, in metres and m/s. The origin is at the centre, with +x right and +y up. |
| `pockets` | Four `[x, y]` centres in metres, clockwise from the lower left. Any marble can enter any pocket. |
| `occupied` | Four booleans in pocket order. A flag can turn false if the marble rolls out or speeds up. |
| `proprio` | `[left_height, right_height, tray_height, roll, pitch, roll_rate, pitch_rate]` in metres, radians and rad/s. |
| `grips`, `grasped`, `wrist_load_n` | Two grip states, whether both handles are held and the vertical handle loads in newtons. |
| `rgb` | Optional 640 × 640 overhead view. Adding RGB keeps all numeric measurements. |

Return `[left_grip, right_grip, left_lift, right_lift, roll]` in `[-1, 1]`. Start with `[1, 1, -1, -1, 0]` until both handles are held, then raise both hands together. Lowering the robot's left hand relative to its right accelerates the marbles rightward. Positive roll accelerates them downward in the image. Keep both grips positive and continue controlling the tray after the last pocket fills. The evaluator ends the episode once the raised tray holds all four marbles for 400 ms. Returning `"stop"` early ends the attempt.

The [precision policy](../tasks/four_marbles/predict.py) provides a complete feedback controller. The [Astra adapter](../examples/astra/tilt.py) instead converts model-selected tilt targets and durations to the same five-value commands.

## Balance

Use `--task balance --level 1` through `--level 5`. Cube indices follow the original table order from left to right. The reference initially holds the left end down at −18°. A probe temporarily places one cube. Distances are measured along the tilted beam. If the cube cannot lift the beam off the stop, the needle can remain near −18° throughout the probe. Only the latest probe appears in the next observation. Save previous actions and measurements in your policy, and clear them on reset. A placement is final.

Use [`--camera-only --camera scale`](../tasks/balance/#reading-the-scale-from-images) to remove `proprio` and `robot` from the observation. The pose of the withdrawing wrist can otherwise reveal the heavier load. The optional Cycles cameras support this mode.

`obs["needle_deg"]` starts empty and then contains one angle in degrees every 40 ms after [first loaded contact](../tasks/balance/#when-the-beam-starts-moving), positive for right side down. The early samples include the impact while the arm withdraws. `--rgb` adds a 640 × 640 oblique view at the decision point. `--camera-only` removes the numeric samples and supplies the same view. See the [complete field list and scoring](../tasks/balance/#policy-interface) and [example controller](../tasks/balance/predict.py).

## Linked Mazes example

| Key | Available | Meaning |
| --- | --- | --- |
| `task` | Always | `"linked-mazes"` |
| `track` | Always | `"discrete"` or `"continuous"` |
| `prompt` | Always | Task goal as a string |
| `instructions` | Always | Track-specific control instructions as a string |
| `step` | Always | Zero-based decision index in the episode |
| `remaining` | Always | Action budget remaining, including this decision |
| `proprio` | Always | Measured carriage `[x, y, yaw, vx, vy, yaw_rate]` in metres, radians and their rates per second |
| `state` | Discrete | `[column, left_row, right_row]` with columns 0–6 from the left and rows 0–4 from the bottom |
| `moved` | Discrete | Whether the previous move succeeded, or `None` on the first step |
| `rgb` | With `--rgb` | Current top-down view as a NumPy array with shape `(height, width, 3)` and dtype `uint8` |

Use the observation and within-episode history for decisions. Case identifiers,
wall layouts and reference routes belong to the evaluator.

- **Discrete** — return one character. `>` and `<` move both pins right and
  left. `U` and `D` move the left pin up and down. `u` and `d` move the right
  pin up and down. A blocked move consumes one action.
- **Continuous** — return three finite values in `[-1, 1]` as a list in
  `[vx, vy, yaw_rate]` order. At 20 Hz the full-scale rates are 0.08 m/s,
  0.08 m/s and 0.65 rad/s. For an action-chunk model, buffer the predictions
  and return one command per call. Clear that buffer on reset.
- Return the string `"stop"` to end the current episode on either track.

## External worker

Use `exec:` to run a different interpreter or a compiled executable. Point at
the interpreter inside your model environment to keep its dependencies separate.

```sh
reasoning-bench run --policy 'exec:/path/to/model-env/bin/python -u worker.py' --split smoke --track continuous --rgb --timeout 120
```

The command is split into arguments with shell-style quoting and executed
directly. The child inherits the working directory and environment. Both
loading methods execute user-supplied code, so use policies you trust.

Read one UTF-8 JSON object per line from stdin. Write exactly one JSON object
per line to stdout, **flush every reply**, and send logs to stderr. Keep the
process alive across episodes. These two example lines from the evaluator
show a reset followed by a first decision with shortened instruction text.

```jsonl
{"op":"reset"}
{"op":"act","obs":{"task":"linked-mazes","track":"discrete","prompt":"Move both pins to the green disks.","instructions":"Return one action.","step":0,"remaining":48,"proprio":[-0.048,0,0,0,0,0],"state":[0,2,2],"moved":null}}
```

The worker answers each request before the next arrives.

```jsonl
{"ok":true}
{"action":"U"}
```

For continuous actions, reply with e.g. `{"action":[0.2,0.0,-0.1]}`.
Signal a worker failure with `{"error":"description"}`. When `--rgb` is set,
`obs.rgb` is a base64 string containing a lossless PNG. The external example
shows how to convert it back to the Python array. Without `--rgb` this key
is absent. The process should exit when it reads EOF on stdin.

Each reply must fit within 64 KiB including its final newline. `--timeout`
sets the external deadline in seconds per exchange, including blocked reads
and writes. It defaults to 60. A timeout ends the worker. Allow enough time
for model startup on the first reset.
