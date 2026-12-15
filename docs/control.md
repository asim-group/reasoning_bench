# Linked Mazes continuous control

The default policy interface controls a planar carriage carrying a rigid bar. With an [arm selected](robots.md), the carriage is passive and a joint-controlled wrist drives it. The orange and blue pins start inside separate mazes. Keep both pins in their passages and bring them to the two green disks together. Moving one pin vertically while keeping the other approximately still requires simultaneous translation and rotation.

The carriage constrains height, pitch and roll. This track measures path selection, steering, contact recovery and precise stopping. The tool starts attached.

## What a policy receives

The [runner](../reasoning_bench/protocol.py) sends the task prompt, instructions, step index, remaining action budget and `proprio` at each decision. Use `--track continuous --rgb` for a [vision policy](policies.md). The overhead camera returns a fresh `uint8` image of shape `(352, 1056, 3)` in Python. A JSON Lines worker receives a base64-encoded PNG. The continuous track omits grid indices and discrete motion feedback.

`proprio` is a six-element list in this order.

| Values | Measurement | Units |
|---|---|---|
| `x, y` | Bar midpoint relative to the fixture center | m |
| `yaw` | Rotation about the vertical axis | rad |
| `vx, vy` | Midpoint velocity | m/s |
| `yaw_rate` | Angular velocity | rad/s |

Positive X points right in the overhead image, positive Y points up and positive yaw rotates counterclockwise. The initial pose is `[-0.048, 0, 0]`. At `[0.048, 0, 0]` both pin centers coincide with their goals. The pins are 0.240 m apart.

## What a policy sends

Return one list of three finite values in `[-1, 1]` per decision. Each component sets the rate of the corresponding position target. The runner also accepts `"stop"` to end a trial voluntarily.

| Index | Controlled axis | Rate at +1 | Target change over 50 ms in free space |
|---|---|---:|---:|
| 0 | X | 0.080 m/s | 4 mm |
| 1 | Y | 0.080 m/s | 4 mm |
| 2 | Yaw | 0.65 rad/s | 0.0325 rad |

For example, near zero yaw, `[0, 0.975, 1]` commands the midpoint upwards at 78 mm/s. The yaw command contributes about −78 mm/s at the orange pin and +78 mm/s at the blue pin. This targets an approximately stationary orange pin while the blue pin moves up. The observed speeds depend on servo response and contacts.

One decision spans 50 MuJoCo steps of 1 ms each, giving **20 Hz** control. Every step integrates the requested rates into the three servo targets. Each translation target stays within 3 mm of its measured position, and yaw stays within 0.025 rad. This limits the accumulated command when a wall blocks motion. For the reference carriage the actuator limits are ±6 N on each translation axis and ±0.50 N·m on yaw.

`[0, 0, 0]` holds the bounded target. The carriage may still coast or press against a wall. A light contact consumes time without any automatic retreat or cell alignment. The policy must steer away. A new command never rewrites the simulated positions or velocities.

## Scoring and termination

**Success** requires 80 consecutive milliseconds with both horizontal pin errors at or below 1.5 mm, each absolute translation speed below 5 mm/s and absolute yaw rate below 0.03 rad/s. A transient crossing earns no credit. Success and faults can end the final command early.

| Reason | Condition |
|---|---|
| `control_budget` | 500 commands elapsed, covering 25 simulated seconds |
| `contact_limit` | Any contact exceeds 20 N normal force or 0.5 mm penetration |
| `motion_limit` | The upper bound on pin travel exceeds 0.5 mm in one physics step |
| `invalid_physics` | A simulator warning or nonfinite joint position or velocity |
| `invalid_action` | The runner rejects an action before advancing physics |
| `stopped` | The policy stops early, or a caller requests an interim result |

To detect possible tunneling, the scorer bounds pin travel by midpoint displacement plus the rotational arc, `hypot(Δx, Δy) + 0.120 × abs(Δyaw)` in meters. The 0.5 mm step limit is one quarter of a wall's thickness. The simulator also evaluates overlap and force at the end of every millisecond. These thresholds apply to this simulated fixture.

`result()` reports success, reason, commands attempted, simulated seconds, scene hash, peak normal force, maximum penetration, and final left and right errors in millimeters. `contact_steps` counts 50 ms command intervals containing any contact, including a truncated last interval. Compare success on both members of each pair. The number of continuous commands has no direct conversion to the length of a discrete plan.

## Run a headless reference

The reference computes waypoints from both exact wall maps using breadth-first search. It then uses measured pose and velocity to command the same servos a model controls. This validates execution under an informed plan. It does not evaluate vision. Create a fresh reference for each layout.

```python
from linked_mazes.control import ContinuousReference, ContinuousTrial
from linked_mazes.layout import pair

for board in pair(0):
    trial = ContinuousTrial(board)
    policy = ContinuousReference(board)
    try:
        while not trial.done:
            trial.step(policy.act({"proprio": trial.proprio()}))
        print(trial.result())
    finally:
        trial.close()
```

For direct Python integration, `step(action)` returns `None`. Malformed commands raise `ValueError` without consuming a step. Calling it after termination raises `RuntimeError`. A renderer is created only on the first `image()` call. An optional `on_frame(trial)` callback runs every 40 ms of simulated time for recording at 25 fps.

Run `python -m unittest -v tests.test_control` to check fractional commands, wall contact and recovery, goal dwell, the time budget, fault handling and paired reference trajectories.
