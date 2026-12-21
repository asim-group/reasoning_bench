# Domino Fork contact audit

On level 3 seed 2, the falling teal endpoint `C_right5` overlapped the table by 1.310 mm at 11.594 s during the stock Panda joint reference, including reset settling. That pair exceeded 1 mm for one 2 ms sample. The worst finger–tile overlap was 0.196 mm. At 1, 0.5 and 0.25 ms the worst table overlap was still 1.106, 1.228 and 1.177 mm respectively.

## What changed

The [impact profile](../../../../tasks/lab/domino.py) uses two collision masks per 18 g tile. A solid box interacts with the table and other tiles with a 1 ms solver time constant. A coincident invisible, massless box interacts only with the arm at 4 ms. The masks exclude duplicate contacts. Tile inertia, friction, hand–table materials, gravity (−9.81 m/s² along Z), action durations and grading are unchanged. The reference now sweeps 31 mm at height 27 mm, leaving clearance above the first falling tile. Stock travel was 39 mm at height 23 mm.

The unpublished prototype included these changes with independent finger slides and 20 ms joint stops. The final profile uses the [existing Panda mimic constraint and 4 ms joint stops](../../../../tasks/lab/core.py). Both use four physics substeps.

## Scripted controls

[Reference measurements](physics-reference.json) use MuJoCo 3.14.0 on level 1 seed 0, level 2 seed 3 and level 3 seeds 2 and 3. Each layout has two step settings and three runs per setting. The joint reference uses each Panda palm, and the hybrid reference uses the segmented palm. Each row below summarizes 24 runs over four layouts.

| Setup | Integration steps (ms) | Solved | Largest overlap (mm) | Largest hand force (N) | Largest hand impulse (N·s) |
|---|---|---:|---:|---:|---:|
| Stock | 2, 1 | 24/24 | 1.4374 | 15.644 | 6.5282 |
| Independent prototype | 0.5, 0.25 | 24/24 | 0.3942 | 11.527 | 0.0340 |
| Coupled `impact-v1` | 0.5, 0.25 | 24/24 | 0.4048 | 12.580 | 0.0347 |

All three matrices ran without MuJoCo warnings. The stock comparison includes both motion and physics changes. At equal integration steps of 0.5 and 0.25 ms on level 3 seeds 2 and 3, the segmented joint reference reached 1.157–1.228 mm overlap on stock and 0.230–0.387 mm on `impact-v1`. The prototype and coupled runs share identical commands. The coupled profile increased peak hand force in 22 of those 24 comparisons and maximum overlap in 15.

## Why couple the jaws?

[Contact diagnostics](physics-contacts.json) replay the numeric commands from [seed 2](../domino-astra-001/domino-fork-0002/episode.json) and [seed 3](../domino-astra-001/domino-fork-0003/episode.json) with the rated Panda servo and segmented palm. These unscored replays use no new model decisions. Seed 2 ends after the same eleven commands with only row A solved. Its explicit model stop is absent from the action list.

On seed 3, command six pushes the red branch in row C. The left pad keeps pressing `C_left0` after it falls past 45°. The independent prototype’s 0.5 ms replay spent its budget. At 0.25 ms the same commands tripped the 8 ms overload rule above 75 N. Repeating the exact 0.5 ms actuator signals at finer steps also triggered overload.

| Seed 3, identical commands | Peak slide overtravel at 0.5 / 0.25 ms | Outcome at 0.5 / 0.25 ms |
|---|---:|---|
| Stock, refined offline | 2.203 / 2.040 mm | overload / budget |
| Independent prototype | 2.865 / 3.069 mm | budget / overload |
| Prototype with 4 ms stops only | 0.047 / 0.048 mm | overload / overload |
| Coupled `impact-v1` | 0.036 / 0.039 mm | overload / overload |

Overtravel measures how far one slide moved below its zero stop after integration. Contact depth measures overlap between collision geometries. The 4 ms stops removed most of the slide error. Coupling reduced it further. Both 4 ms variants stopped at command six at 0.5, 0.25 and 0.125 ms. Each run ended on the first sample above 120 N, so the recorded peak depends on that cutoff.

The termination reason stabilized while the cascade timing still varied. On the final profile, six red tiles had tipped at the two supported steps. Only five had tipped when the offline 0.125 ms run ended. Measured finger compliance, tile rebound and cascade timing are still needed to evaluate physical accuracy.
