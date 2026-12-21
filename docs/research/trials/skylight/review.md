# Escapement lighting review

## Evidence

Astra received 21 recorded observations over 7 calls in union-gate-astra-001. Three matched pairs before contact reduce the set to 18 unique frames. The visual reviewer replayed both action streams without model calls. All archived inspection RGB values matched locally. The candidate kept the calibrated 960-pixel framing, physical geometry and materials. The three precontact exposures at steps 266, 267 and 268 matched across variants in both cameras. The integration state remained identical through rendering.

Compare the raw inspection and skylight PNGs for B268 before contact and B275 during opening. The measured gate yaw at B275 is 0.7896 rad and its projected visual estimate is 0.8127 rad in both images.

## Visual judgment

The old overhead source aligns with the inspection viewing direction near the gate. The ball almost hides its own contact shadow. The front rim shows little shadow even though the board is held about 124 mm above the worktop. A light from the right put the right arm shadow across the entire gate. Lower side fill made the shells look flat and worsened the apparent vane angle. The chosen source uses 24 deterministic directions over an ellipse subtending 176 × 160 mm at 800 mm, centred at (-28, 154.4, 800) mm. This clearly separates the marble, rails and tray from their support surfaces. No overlays or simulated shadows were painted onto the captures.

At B268, the reviewer measured mean 8-bit RGB levels on the lit and shadowed side of three fixed patches. The near-ball difference rose from 0.46 to 35.81, the rail difference from 1.56 to 62.35 and the front-edge worktop difference from -2.28 to 39.16. The fixed patches are defined in [compare_skylight.py](../../../../tools/compare_skylight.py). These values measure visibility on one matched pose. They do not measure photographic fidelity or real hardware accuracy.

## Limits

The public tracker removes red pit borders before estimating the marble centre. It detected all 18 unique frames under each source. Its median error rose from 0.427 to 0.525 mm. The median angular error of the visible vane changed from 0.02306 to 0.02309 rad. The new light is a separate evaluation condition. It costs 24 samples per camera exposure versus 16. MuJoCo averages already-clipped OpenGL samples, giving visible discrete shadow bands under tall arm assemblies. The SO-101 plastic and fasteners still look uniform. The sparse end-on view makes wall corners hard to read, and a real-world optical calibration remains outstanding.
