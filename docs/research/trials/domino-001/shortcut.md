# Three color comparisons solve Domino Fork

A scripted controller solved all 16 selected level 3 boards using a single top image
and six precomputed motions. It ignored each gap's horizontal offset, domino spacing
and the entire middle of the image. This exposes a shortcut in the spatial task.
Once the arm motions are calibrated, the controller can choose the side of each
independent row without predicting how a cascade will propagate.

## Measurements

We tested the [coupled Panda gripper](physics.md) in `impact-v1` with MuJoCo 3.14.0. Each set
contains all eight combinations of left and right targets. For the **extreme** set
we maximized the sum of absolute gap offsets for each combination over seeds
0–2047, choosing the larger seed on ties. The **second** set uses the first seed
for each combination. The sets are disjoint. They test coverage of these patterns
and do not estimate random-seed performance.

| Side selection | Sweep height | Physics step | Extreme | Second |
| --- | ---: | ---: | ---: | ---: |
| Compare colors | 27 mm | 0.5 ms | 8/8 | 8/8 |
| Compare colors | 27 mm | 0.25 ms | 8/8 | 8/8 |
| Reverse row B only | 27 mm | 0.5 ms | 0/8 | — |
| Always left | 27 mm | 0.5 ms | 1/8 | — |
| Compare colors | 23 mm | 0.5 ms | 4/8 | — |

Reversing row B toppled all 48 red B dominoes and left all 48 teal B dominoes upright.
Always choosing left solved only the all-left pattern. At 23 mm the hand overloaded on
seeds 1705, 1134, 836, 1719. A dash means that combination was not run.

The 0.25 ms checks reused the same 16 command lists and initial camera images. Across
all 56 simulations the maximum measured penetration was 0.412 mm. No run reported a
MuJoCo warning or an applied external force.

The largest change in peak hand force occurred on seed 1705. Halving the time step
changed the peak from 19.499 N to 38.407 N. Identical task outcomes therefore give
limited evidence about peak force accuracy. These 39 mm strokes extend beyond the 31 mm
reference sweep.

## How the controller works

The controller compares mean green minus red on two fixed rectangles per row of
the 512 × 512 reset image. The smallest absolute difference across all 48
comparisons was 67.10 on the 8-bit channel scale. Positive selects the left sweep.
It chooses three motions before moving and receives no further observations.

We calibrated the [joint commands](shortcut-bank.json) offline with inverse kinematics
on a fixed Panda. The calibration scene used seed 0 from the second set. We
replaced its move templates with constant paths. Sweeps start at x = 0 mm and
y = −88, 0 or +88 mm. The hand approaches at 104 mm, descends to the test
height, sweeps 39 mm in 560 ms and
returns to 104 mm. Every command contains seven joint angles in radians, jaw
opening in millimeters and duration in milliseconds. There is no per-board
inverse kinematics, access to target coordinates or seed lookup by the controller.

The first capture used `lab.pucks.build`, which bypassed the catalog's soft
shadows. We recaptured all 16 views with `lab.catalog.build` and checked
each image against the actual RGB pixels and PNG hash from a local policy
that stopped immediately. All 16 matched. The corrected lighting changed every
original PNG hash. The minimum color margin fell from 69.95 to 67.10.
All 48 side choices, 16 scene hashes and 56 motor sequences, including command
durations, matched the original tests. Those simulations already used the catalog
for physics, so we retained their outcomes and integration times.

The [data](shortcut-tests.json) include catalog and legacy PNG hashes,
left-minus-right differences in row order A/B/C, choices, outcomes, counts of
fallen pieces and physical checks. Each section uses its `columns` array to
label the entries in `rows`. Only the evaluator reads task labels. These were
scripted tests in simulation with no model calls.

## Reproduce one board

Run from the repository root with the package installed and MuJoCo rendering
available. Set `dt` to `0.001` to replay the same commands at 0.25 ms. To test
`flipB`, reverse the second letter in `sides`. To test `blind`, set it to `"LLL"`.

```python
import io
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from lab import domino
from lab.catalog import build
from lab.core import Trial
from lab.experiment import picture, run
from PIL import Image

path = Path("docs/research/trials/domino-001")
bank = json.loads((path / "shortcut-bank.json").read_text())
seed, height, dt = 141, 27, 0.002
board = build("domino-fork", seed, 3)
domino.configure(board)
with closing(Trial(board)) as trial:
    frame = picture(trial, "top")

rgb = np.asarray(Image.open(io.BytesIO(frame)), dtype=float)
color = rgb[:, :, 1] - rgb[:, :, 0]
sides = ""
for y in (344, 256, 168):
    strip = color[y - 12 : y + 12]
    sides += "L" if strip[:, 80:155].mean() > strip[:, 357:432].mean() else "R"
actions = [a for row, side in zip("ABC", sides) for a in bank[str(height)][row + side]]
record = run(
    "domino-fork",
    seed,
    3,
    actions=actions,
    interface="servo",
    camera_only=True,
    model="frozen-controller",
    domino_profile="impact-v1",
    dt=dt,
)
print(sides, record["integration_ms"], record["reason"])
```
