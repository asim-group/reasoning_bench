# Which tasks require a second observation?

**Prioritize a hidden load and a movable support.** In the current lab, many episodes reward selecting a sequence of supplied motions. A more discriminating test gives the same policy identical starting observations across two episodes and makes it discover which of two incompatible placements will stay upright.

## Evidence from the Panda lab

I reconstructed the [IK library](../../tasks/lab/experiment.py) at each decision in the [16 level-3 first attempts](../baselines/lab/seed-2/summary.json). All **318 submitted vectors** matched supplied candidates exactly. Each batch was a concatenation of whole strokes, including seven final vectors that the original completion rule skipped. Eight tasks used a single actor call. These results establish how much assistance was available. They cannot establish which cues the model used internally.

| Control | Measured result |
| --- | --- |
| Frozen [Pallet Cycle](../baselines/lab/seed-2/pallet-cycle/round-001/episode.json) commands | The same 50 absolute targets succeeded for **24/24 color orders** at 2 ms, with no replanning. Colors change but every goal rotates the row left by one bay. |
| Fixed [Cantilever](../../tasks/lab/assembly.py) placements | Offsets of 10, 30 and 70 mm in bar order succeeded on both pedestal layouts at 2 ms and 1 ms. The library supplied the layout-specific poses. |
| [Twin Pin](../../tasks/lab/assembly.py) prompt arithmetic | Match plug spacing to the difference between slot coordinates and seat at their midpoint. |
| [Spring Latch](../../tasks/lab/mechanisms.py) initial readings | Subtract the keeper midpoint from the ear height. The target sign selects front or rear. |
| [Elbow Route](../../tasks/lab/pucks.py) library names | Read directed edges from the offered stroke names and search from the opposite middle station to the goal. The graph itself exposes the openings. |

The last three rules each matched **100/100 reference plans** on level-3 seeds 0–99, before any movement. Those are plan comparisons. Only the first two rows report physical trials. For Pallet Cycle, I replayed the first response in `joints` mode on the first seed for each distinct prompt, starting at zero and ending at 58.

## Ranked experiments

1. **Hidden ballast bridge.** Two sealed beams have equal total mass and opposite internal offsets. Lift slightly, estimate the sign of the wrist moment, then test a movable support before removing a temporary prop. Swap the ballast between twins. Bound the travel so the stable support intervals are disjoint. Measure load sharing after withdrawal. Replay each twin's placements on the other and repeat with wrist feedback masked.
2. **Two-stage braking.** Give the witness slider and payload a shared hidden surface. A first short push measures resistance. A second, faster push distinguishes surfaces with similar low-speed response. Require the payload to coast through a gate and stop in a pocket. Sweep release speeds on both twins and reject pairs with a shared robust winning interval. Compare one probe, two probes and swapped readings.
3. **Concealed compliant socket.** Behind an identical collar, mirror a floating guide. Probe from two sides, infer its lateral play and align an asymmetric plug before twisting. Cap force to prevent a brute-force sweep. A fixed straight insertion and the mirrored correction should each fail on at least one twin. Verify insertion depth and retention after release.
4. **Moving gate under cover.** A tile displaces a concealed return spring on its first passage. The second opening depends on how far that spring rebounded. Track a visible indicator, reposition the pusher and time the crossing. Vary damping independently of layout. Compare live observations with delayed and frozen readings under the same simulated clock.

## Admission checks

- Match initial images, prompt, telemetry, action bounds and available commands across each pair. Withhold internal parameters, solution labels and target-specific waypoints. Test the public interface for leaks.
- Confirm both variants are physically solvable at two integration steps, with realistic tolerance to placement error. Verify that changing the diagnostic observation changes the required decision.
- Score both twins together on held-out geometry and material combinations. Report first attempts separately from retries. Compare closed-loop control with a frozen sequence, an initial-state rule and a feedback ablation under equal action budgets.
- Keep IK-assisted planning and direct servo results separate. A servo-only failure can arise from motor control. An assisted policy that fails only when feedback is withheld provides stronger evidence of active inference.
