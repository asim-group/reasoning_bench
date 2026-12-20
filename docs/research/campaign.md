# Physical reasoning experiments

The [difficulty audit](difficulty-review.md) found that every one of 318 submitted level-3 joint vectors in the earlier Panda runs matched a supplied IK option. A fixed sequence solved all 24 Pallet Cycle color orders. A high score there provides limited evidence of motor planning. Keep those baselines intact and report new control conditions separately.

## What changed in Blind Brake

The [task guide](../../tasks/lab/#blind-brake) describes the two-lane collision experiment. An independent [review](blind-brake-review.md) reproduced a bypass by reversing the two impacts. Scoring now checks the collision order, requires the rear receiver to settle, rejects hand contact with either blue puck and scores paired outcomes. Two templates describe the same setup on both variants. The launch timing is up to the actor.

### First attempts

Each row below used seeds 0 and 1, level 3 and a 50 mm target with a 4.5 mm radial tolerance. The actor sent 12 numeric joint commands per trial and could use the public IK templates. Every Astra run took two model calls per episode. Logs retain unsuccessful attempts. The summaries below use the updated pair score over the original action records.

| Policy and observations | Launch durations in seed order | Final front blue x | Episodes | Pairs |
| --- | --- | --- | --- | --- |
| [Astra, MuJoCo and position readings](trials/brake-001/) | 270, 270 ms | 93.9, 56.5 mm | 0/2 | 0/1 |
| [Astra, Cycles and position readings](trials/brake-cycles-001/) | 280, 280 ms | 86.9, 52.9 mm | 1/2 | 0/1 |
| [Astra, Cycles without object readings](trials/vision-001/) | 270, 260 ms | 93.9, 61.7 mm | 0/2 | 0/1 |
| [Private reference](trials/reference-001/) | 350, 290 ms | 49.3, 48.3 mm | 2/2 | 1/1 |

These are individual trials. They cannot establish a renderer effect. In a separate [Friction Lift servo trial](trials/direct-001/) Astra stopped after 13 commands and five calls with no candidate trajectories. That failure could reflect motor control difficulty. The policy still sees the joint limits and a local Jacobian.

### What the policy saw

| [Initial overhead view](trials/vision-001/blind-brake-0000/observation-0-0.png) | [After calibration in a separate review run](trials/review-001/round-001/observation-6-1.png) |
| --- | --- |
| ![Covered calibration and target lanes](trials/vision-001/blind-brake-0000/observation-0-0.png) | ![Oblique camera showing both pucks after the probe](trials/review-001/round-001/observation-6-1.png) |

The first Cycles trial showed subpixel differences from numerical settling. After rounding only the exported poses to six decimals, all three camera PNGs matched exactly across seeds 0 and 1 on the test machine. This preserves the integrated MuJoCo state. The [independent reviewer](trials/review-001/round-001/verdict.json) gave a separate seed 1 run 4/5 for physics and 4/5 for visuals. The [two-step audit](trials/review-001/round-001/audit.json) measured peak hand forces of 2.319 N and 2.154 N. The oblique view partially hides track contact. A simulated score cannot establish the transfer error on a physical robot.

### Harder conditions

The [transfer cases](../../tasks/lab/brake_transfer.py) cross friction with ballast. The table shows launch durations that passed the resting-position sweep at **both** 0.50 and 0.25 ms integration steps. It covers the benchmark's numeric Panda motion, in 10 ms increments over 200–350 ms. Other strokes may work. Both groups use a longer cover with a marked leading edge and a smaller center dot inside the target ring.

| Seed | Target x in mm | Rear amber x after probe in mm | Rear blue x in mm | Launch in ms |
| --- | --- | --- | --- | --- |
| 8 | 47 | −23.0 | 28.6 | 270, 280 |
| 9 | 47 | −13.6 | 47.5 | 320, 330 |
| 10 | 47 | −1.0 | 65.2 | 300, 310 |
| 11 | 47 | −16.4 | 38.3 | 250, 260 |
| 12 | 70 | −6.4 | 56.8 | 240 |
| 13 | 70 | −17.2 | 41.7 | 270 |
| 14 | 70 | −23.0 | 28.6 | 230 |
| 15 | 70 | −16.4 | 38.3 | 210 |

All 16 private reference runs passed across the two steps. The largest endpoint shift was 1.1 mm. Swapping the reference launches within each four-condition group failed 48/48 times across both steps. The original −6 mm decision threshold cannot distinguish any of seeds 12–15. A larger table can still memorize these finite conditions.

### Can one sequence explain the successes?

On the [70 mm transfer group](trials/transfer-001/) Astra received byte-identical initial Cycles images, the language goal, joint feedback and candidate IK poses. Numeric object telemetry was withheld. It made two calls per episode. In seed order 12–15, it chose 230, 250, 230 and 210 ms. The last two launches succeeded for a **pair score of 1/2**.

| How the commands were selected | 0.50 ms integration | 0.25 ms integration |
| --- | --- | --- |
| Recorded commands on their original condition | 2/4 | 2/4 |
| Best single recorded sequence held fixed | 1/4 | 1/4 |
| Swap the commands within each adjacent pair | 0/4 | 0/4 |

This [32-replay comparison](trials/transfer-001/cross-replay.json) establishes that the successful trajectories were sensitive to the hidden condition. Sampling variation can still change model responses. Establishing causal use of the probe requires repeated trials with swapped or withheld **observations** before the agent decides. The swaps above exchange completed commands.

```bash
python tools/check_brake_transfer.py docs/research/trials/transfer-001 --out runs/transfer-replay.json
```

The [initial critic](trials/transfer-001/blind-brake-0012/initial-verdict.json) flagged a blocked view of the impacts. The [updated inspection sheet](trials/transfer-001/blind-brake-0012/contacts.png) follows the same failed commands with separate views of the rear and front collisions. Each peak comes from summed normal forces at a physics substep and uses the corresponding pre-integration pose. The critic's rating concerns the presentation and simulation. The [failed rollout](trials/transfer-001/blind-brake-0012/audit.json) stays in the evaluation.

## Continuing experiments

The [local sensitivity worker](../../tools/continuous_lab.py) varies mass, sliding friction and bumper parameters. Each sample replays one fixed reference at two time steps. Track misses separately from invalid dynamics and step-sensitive outcomes. The ranges are engineering stress tests. Check `runs/continuous/physics-v2/summary.json` and the exclusive lock on its journal before resuming the same output directory. The worker honors a `STOP` file. A local batch runs for up to seven days and can resume its journal after interruption. It has no model or Git access.

The worker flagged [sample 5](trials/refined-005.json), a mass perturbation of level 3 seed 5. The same commands missed the 4.5 mm radius at 0.50 ms and passed at three finer resolutions. Radial errors were 4.6854, 4.2706, 3.7257 and 3.5881 mm at 0.50, 0.25, 0.125 and 0.0625 ms respectively. The original classification remains step-sensitive. This is a stress case outside the scored presets. Reproduce the four integrations without modifying the running journal using `python tools/continuous_lab.py --refine-index 5`.

The [next boundary case](trials/refined-013.json) remains **unresolved**. In sample 13 the amber masses increased by 4.81% and the blue masses fell by 3.28%. The 6 mm scoring radius yielded pass, miss, pass, miss as integration steps halved. The finest two simulations put the receiver 5.931 and 6.416 mm from the target. Their landing positions differed by 0.493 mm, larger than the smaller 0.069 mm margin to the cutoff.

The offline `--refine-index` diagnostic now sums the horizontal force on the blue bumper over each loaded substep and measures center velocities at the last loaded substep. From 0.125 to 0.0625 ms, the blue bumper impulse rose from 0.02941 to 0.02958 N·s and the blue exit speed rose from 0.3989 to 0.4013 m/s. A change of verdict, invalid physics or a position shift exceeding the smaller radial margin flags the two finest simulations for further inspection. This diagnostic leaves the original study and benchmark scores intact.

The development loop is separate from the worker. On each pass, check pending results and Git changes, retain failed trials, run a new control or fix a specific defect, and have an independent critic inspect the evidence. Verify replay before publishing. A single accepted inspection closes only that trial.

1. Compare frozen, swapped and image-based probe feedback on unseen contact conditions. Keep level, control mode and action budget fixed.
2. Prototype the [hidden ballast bridge](difficulty-review.md#ranked-experiments). Require a physical probe, disjoint stable support intervals and independently measured support loads.
3. Measure contact force sensitivity and film the same camera pose on a real setup before inferring transfer. Compare camera calibration, puck trajectories, stop distances, force traces and repeatability. Record the measurement uncertainty. Keep appearance, physical fidelity and task difficulty as separate findings.

The checked-in trials replay offline. For example, `reasoning-bench replay docs/research/trials/vision-001` checks the recorded actions and physical outcomes. New model evaluations are stochastic.
