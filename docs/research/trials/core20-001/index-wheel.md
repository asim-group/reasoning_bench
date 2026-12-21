# Index Wheel force diagnostic

The largest recorded load changes because a nearly closed finger can catch the crank during withdrawal. The 2 ms and 1 ms maxima measure different events. All nine frozen-command rollouts completed the level 3 seed 2 task in 15.96 s with zero MuJoCo warnings. The [measured values](index-wheel-contact.json) retain the original command digest.

| Integration step | Peak normal load | Peak time | Command | Width at half peak | Highest 20 ms mean | Total normal impulse | Final rotor angle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 ms | 13.421 N | 2.992 s | 3 | 2 ms | 3.220 N | 1.250 N·s | −60.559° |
| 1 ms | 45.886 N | 14.889 s | 15 | 1 ms | 3.768 N | 1.278 N·s | −60.796° |
| 0.5 ms | 45.882 N | 14.888 s | 15 | 0.5 ms | 3.889 N | 1.245 N·s | −60.443° |
| 0.25 ms | 41.956 N | 14.8885 s | 15 | 0.25 ms | 3.818 N | 1.235 N·s | −60.373° |

The native controller samples the same 15 numeric joint commands at each integration step. Holding all nine recorded actuator inputs at the 2 ms clock yielded peaks of 13.421, 14.976, 13.176 and 42.048 N respectively. Peak force remains sensitive to contact timing. At matched timestamps the native 1 ms and 0.25 ms runs differed by at most 0.423° at the rotor and 0.0833 mm at the hand tip.

## Contact mechanism

At 2 ms the maximum came from crank cylinder 103 against the left finger shank 141. During the final lift the closed left pad 142 touched the crank. The largest 20 ms mean occurred earlier during the last push. At 1 ms the two pad contacts carried 22.97 and 22.92 N, with 183 mm/s tangential slip and 4.3 mm/s normal approach. The finger was 18 nm below its joint stop, generating a 41.10 N stop reaction. At 2 ms it was 11 nm above the stop and the lift event peaked at 8.78 N.

Restoring the 1 ms pre-impact state and placing the stop 1 nm below the current opening reduced that single-step force to 8.60 N. Engaging the stop on the 2 ms state raised it to 47.33 N. A separate 1 ms diagnostic reduced sliding friction from 1.1 to 0.5 and reduced the force to 19.36 N. These one-step tests isolate the interaction of sliding friction and stop engagement. None changed the scored physics. Absolute real-world force requires measured pad and stop compliance.

## Release pilot

The [2 and 1 ms pilot](index-wheel-motion.json) moves only the three lift endpoints 2 mm away from the push along X. Durations, jaw opening, contact parameters and the other 12 numeric commands stay identical. Across both directions and all three radii both paths solved 12/12 trials each. The largest withdrawal peak fell from 46.72 to 0.67 N and all late pad contacts disappeared. Full-run peak load and maximum 20 ms mean never increased. On seed 4 at 1 ms the withdrawal-only peak rose from 0.572 to 0.666 N. The largest individual angle-error increase was 0.000304° on seed 5 at 1 ms.

The [0.5 and 0.25 ms comparisons](index-wheel-fine.json) cover the same six geometries. Across all four step sizes, the original and revised commands solved 24 cases each. The new path eliminated all 12 late pad catches. Its worst withdrawal load was 0.714 N. This mitigates a particular motion. It leaves absolute force calibration against a real jaw stop and pad unresolved.

## Current joint library

The joint library now backs away along X as the gripper lifts. The [named hybrid strokes](../../../../tasks/lab/mechanisms.py) still use the original targets to preserve existing replays. The solver, limits, pad friction, time budget and scoring rules are unchanged. The withdrawal check on seed 2 can be repeated from the repository root.

```sh
python -m unittest -v tests.test_lab_mechanisms.MechanismTests.test_wheel_joint_lift_clears_the_crank
```

## Can an agent plan the motion?

[Astra](../index-astra-001/) solved **one of two** level 3 cases without the joint library. It received top and side RGB, arm feedback and a local Jacobian. The model chose each joint target by name. It received no target joint vectors or numeric object poses. We checked all 18 input images against their stored digests and replayed the executed commands.

| Case | Last input before the final batch | Result |
| --- | --- | --- |
| Seed 2, −60° | [Side view](../index-astra-001/index-wheel-0002/observation-3-1.png) | Both finger pads pressed the disc on command 5. The hand exceeded the force limit before turning the wheel. |
| Seed 4, +60° | [Top view](../index-astra-001/index-wheel-0004/observation-10-0.png) | The wheel stopped at +59.83° after 12 commands. |

[Replaying the commands](../index-astra-001/dynamics.json) at 2, 1, 0.5 and 0.25 ms preserved both outcomes. The failed approach loaded the disc at 171–195 N in simulation. It occurred before turning the crank. The earlier reference issue occurred during withdrawal. Two cases cannot establish a preference for either direction.

```sh
reasoning-bench run --task index-wheel --level 3 --interface servo \
  --palm-profile segmented-v1 --named-joints --rated-joints --camera-only \
  --model codex/gpt-6.3-astra --seeds 2 4 --max-calls 12 --live
```
