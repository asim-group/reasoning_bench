# Level 3 joint-control campaign

[Results by task](summary.json) · [Design log](../design/cycle.json) · [50-command video](../../../../tasks/lab/beam-50.mp4) · [Task gallery](../../../../tasks/lab/)

The actor was GPT-6.3 Astra in an isolated Codex session with six requests per episode. It saw RGB, public measurements and a library of unranked IK trajectories. It sent absolute motor targets for seven joints, jaw opening and duration. No named actions were executable. The design loop used separate sessions for generation and assessment. The same model family filled all three roles.

| Stage | Result |
| --- | --- |
| First attempt at nominal integration | 16/16 goals reached in 311 commands |
| First attempt at both integration settings | 15/16 physical audits passed |
| First attempt with the original reviewer threshold | 7/16 accepted |
| After a policy retry on Shuffleboard | 16/16 physical audits passed |
| After additional views and three fresh runs on revised sliding physics | 16/16 have a recorded pass on both review criteria |

Only the first three rows describe a single pass through the task list. The last row combines iterations at different code revisions. It measures progress during development. A new held-out evaluation is needed to estimate generalization. Scores from the separate paired tasks are excluded.

## What changed during the runs

- [Shuffleboard](shuffleboard/round-001/audit.json) succeeded at 2 ms and failed at 1 ms. The actor received the measured final positions and [retried](shuffleboard/round-002/episode.json). Both settings then passed.
- A numeric withdrawal in Slot Turn hooked the workpiece during the preliminary controller check. Backing away during the lift reduced the peak from 93.2 N to 15.3 N before the first policy run. The geometry and tolerances stayed fixed.
- The initial sliding trials had similar end poses with very different contact durations. We retained the original attempts, integrated the sum of normal forces, and measured the complete submitted batches at 2, 1, 0.5 and 0.25 ms. We then reran [Elbow Route](elbow-route/refined/round-001/), [Sliding Rack](rack-sort/refined/round-001/) and [Slot Turn](slot-turn/refined/round-001/) with a fresh actor, finer integration and mandatory withdrawal. Each succeeded with the hand at 104 mm.
- New review views show the grasp in transit, the jaw separation during release and the clearance through both gates. The camera sheets use simulation poses. The spectator video uses single-pass MuJoCo shading. Studio images use Cycles.

[![Measured clearances from both gate passages](elbow-route/refined/clearance/passages.png)](elbow-route/refined/clearance/verdict.json)

At one sampled crossing, the simulated tile cleared the barrier by only **0.3 mm**. Contact geometry and calibration errors of that scale could change the outcome on hardware.

Each task keeps its first attempt in `round-001`. The [summary](summary.json) indexes every assessment in chronological order. `inspection`, `optical` and `transport` contain additional reviews of the same motion. `refined` contains new runs and any follow-up reviews. The model's complete numeric reply can be longer than the executed trajectory when the earlier release condition ended an episode. `batch.json` re-integrates the complete reply with the revised rules. `step-sweep-base.json` uses the recorded prefix and `step-sweep-full.json` includes the actor's unused withdrawal. These re-integrations do not count as additional model attempts.

## Generated structures

Astra assembled the [round 9 design](../design/round-009/blueprint.json) with [50 explicit motor commands](../design/round-009/joints/episode.json) in a separate joint trial. At rest the two feet carried 2.488 and 2.574 N, matching the weight of the 516 g structure. The reviewer rated both the [hybrid run](../design/round-009/optical/verdict.json) and the [joint run](../design/round-009/joints/verdict.json) 4/5 for physics and visuals with updated camera evidence.

[![Offline rendering of three recorded states](../design/round-009/joints/studio.png)](../../../../tasks/lab/beam-50.mp4)

The [25-round log](../design/cycle.json) contains 4 accepted rounds, 14 requests for inspection and 7 rejected designs. The final two rounds used identical views of the same successful 50-command run. The [first rating](../design/round-024/verdict.json) was 3/5 for visuals and the [second rating](../design/round-025/verdict.json) was 4/5. This disagreement reveals reviewer variability. The loop now prevents automatic regrading of identical evidence. Treat that last visual acceptance as inconclusive.

To test the narrow overhangs, we independently offset each upper beam along Y by −10 to +10 mm in 2 mm steps in isolated copies of the final state. We let each copy settle for two seconds. A stack counted as upright when every part tilted less than 5 degrees and dropped less than 5 mm. The [round 9 structure](../design/round-009/joints/stability.json) stayed upright in 22/22 cases. The [round 24 structure](../design/round-024/stability.json) stayed upright in 17/22. Moving the ivory beam 6 mm outward made it tip. These sensitivity checks do not modify an episode or its score.

All results are simulated. The materials, camera response and contact compliance remain uncalibrated against physical hardware.
