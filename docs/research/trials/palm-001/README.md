# Panda palm contact audit

The [34-piece palm](../../../../tasks/lab/palm.py) (`segmented-v1`) reduced the 95th percentile of
visible clearance at first simulated contact from **10.56 to 0.77 mm** across
640 flank approaches. A positive gap means the collision model stopped the probe
early. The [2.5 mm radius probe](../../../../tools/check_palm.py) approached 320
positions from both sides. Gaps above 2 mm fell from 498 to 8.
[Probe measurements](palm-1018-probe.json) can be reproduced from the repository root.

```sh
python -m tools.check_palm
```

## Why the dial stopped the hand

We replayed the [recorded Planar commands](../planar-astra-cycles-001/) at 1 and
0.5 ms and measured the minimum distance from the palm triangles to the dial
box. The stock collision mesh touched the case while the visible palm remained
6.45 mm away on seed 209 and 6.25 mm away on 210 at 1 ms. For diagnosis we
disabled only palm contact with the case and, where needed, its trim. Poses
matched through the original stop. At both steps the visible shell reached the
case **203 ms later** on 209. On 210 it cleared the case by at least **2.95 mm**
through the remaining command. Neither diagnostic changes the original score.

## Stress tests

The [contact measurements](contacts.json) compare MuJoCo 3.14.0 with the bundled
visual meshes. Hardware clearances and compliance remain unmeasured.

* **Coverage.** Clipping 7,078 triangles into 8,433 polygons placed every corner
  within 1.002 μm of its assigned convex piece. Convexity extends this bound to
  polygon interiors. MuJoCo missed 2 of 12,073 static probes at 2 μm radius and
  none at 10 μm. Both misses persisted without overlap.
* **Seams.** A 100 g probe free to translate along all three axes registered all
  2,464 strikes around 22 cut intersections. Removing the 2 μm overlap changed
  centered peak loads by at most 0.012 N. Halving the time step changed peaks by
  up to 6.52%. A single-axis guide jammed against slopes and inflated forces.
* **Joint sweeps.** We varied the first joint to find 384 palm contacts with the
  dial, checking the preceding 10 mrad for other collisions. In 17 poses every
  visible arm surface remained over 1 mm away. The largest gap was 3.97 mm.
  These kinematic samples do not establish trajectory reachability.

## What changed in motion

We [replayed 24 recorded command lists](replays.json) at 1 and 0.5 ms with
the new palm. All 20 original successes held at both steps. At 1 ms every
successful trajectory reproduced the stored physics and transfer measurements.
Of the four failed Astra command sets, two still triggered overload and one
hit the dial. Seed 210 cleared the dial and ran out of commands while holding
the weight. It still earned zero credit.

```sh
python -m tools.check_palm_replay --out runs/palm-replay.json
```

In [28 paired camera checks](optics.json), switching only the collider
changed zero pixels. These cover 24 MuJoCo views and four Cycles views at
matched poses before contact. The geometry is invisible to the camera.
An actual collision can still change an image by moving the arm or the load.

In a [separate scripted control test](wrist.json) we reused the first six
joint commands of an earlier Astra attempt, then estimated the load from
two wrist orientations. Returning the wrist before transport solved 16 of
16 placements. Ignoring the offsets solved none. Keeping the wrist turned
solved eight and struck the dial with the fingers in the other eight.
These trials test the motion and feedback available to a policy. They do
not add to Astra's scores.
