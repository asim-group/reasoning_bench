# Two-pan workshop balance

[Open the URDF](workshop.urdf) · [Open the MJCF](workshop.xml) · [Watch a 1 g imbalance](workshop.mp4) · [Numerical results](../../../docs/baselines/workshop-calibration.json) · [Robot task](../)

[![Two swinging copper pans carrying 50 g and 51 g in MuJoCo](workshop.png)](workshop.mp4)

## Source and reconstruction

The [Baden-Württemberg teacher training project](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/material/) publishes a buildable mechanical balance. The [assembly drawing](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/waage_gesamtzeichnung.pdf) shows the suspension. The [part drawings](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/waage.pdf) specify the geometry. The [project brief](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/03_projektdeckblatt_20.02.2013.pdf) describes the knife edge and the suspended pans.

This repository contains an independent [parametric reconstruction](../../../tools/build_workshop_balance.py) from those dimensions. The original drawings and DWG remain with their publisher. We have no scan, measured damping or calibration data from a particular manufactured specimen.

| Part | Geometry used in the standalone model |
| --- | --- |
| Two moving plates | 300 × 25 × 5 mm with a semicircular lower section of inner radius 45 mm and outer radius 70 mm. The drilled holes are 13 mm from either end. |
| Support | 80 × 80 × 10 mm foot, 150 mm tapered column with a 30 mm bore and a V seat |
| Pans | 82 mm outside diameter, 70 mm opening, 39 mm spherical radius. Each suspension pivots independently at the pin axis, 137 mm from the fulcrum. |

**Model choices.** The two-pan assembly has one main hinge and two pan hinges. It has no motors, position commands or scripted motion. The knife edge is an ideal hinge with ±18° travel. We model each set of three wires and its pan as one rigid pendulum. We assume 75 mm of vertical suspension, a 1 mm copper sheet and centered loads attached to the pans. The model omits fastener details, the movable tare weight, string stretch, play and dry friction. Density and viscous damping in the XML are estimates. MuJoCo computes moving masses, centres of mass and inertia from the closed meshes and analytic solids. The default load is 50 g per side.

## Load the two-pan URDF

The [URDF](workshop.urdf) is an export of the same reconstructed geometry, with a 50 g test load centred on each pan. Keep the three STL files beside it. The model has three free hinges and no actuators. Each load contributes to the inertia of its own pan. For a different pair of captive loads, regenerate the file. The standalone model uses no external contacts. The [Panda manipulation task](../) uses a separate colliding deck and free weights.

```bash
python tools/export_workshop_urdf.py --left-g 50 --right-g 51 --out runs/one-gram/workshop.urdf
python -m unittest tests.test_workshop_urdf
```

The [parity test](../../../tests/test_workshop_urdf.py) compares mass properties, eight seconds of free motion and the settled angle of the two formats in MuJoCo. Both formats share the same assumptions about the mechanism.

## Check the physics

Run these commands from the repository root after [installation](../../../README.md#quick-start). The first two work without rendering. The movie needs the video extra and OpenGL.

```bash
python tools/calibrate_workshop.py
python -m unittest tests.test_workshop tests.test_balance_physics
python tools/render_workshop.py --left-g 50 --right-g 51 --out runs/one-gram.mp4
```

The [check](../../../tools/calibrate_workshop.py) releases the beam from horizontal under gravity at 11 different loadings. It compares each settled angle with the angle at which the net moment about the fulcrum vanishes. At equilibrium each hanging pan transmits its weight at its pin. The check then briefly applies an angular impulse to an equally loaded beam and compares the decay with a linearized pendulum. Both calculations use the model's inferred mass properties.

| Check | Calculation | MuJoCo |
| --- | ---: | ---: |
| 50 g left and 50 g right | 0° | 0° |
| 50 g left and 50.5 g right | 2.5271° | 2.5271° |
| 50 g left and 51 g right | 5.0437° | 5.0437° |
| Oscillation period at equal load | 3.6025 s | 3.6009 s |

The largest static discrepancy in [the recorded sweep](../../../docs/baselines/workshop-calibration.json) was 0.000923°. This measures numerical consistency under the assumptions above. Accuracy on a physical apparatus is unknown.

### Compare with a physical balance

With a matching two-pan build, tare the empty pans, place known masses at their centres and record the stable angle relative to horizontal. Use physical measurements only. Positive angles mean the right side is lower. The CSV header is `left_g,right_g,angle_deg`. Enter the **added** masses in grams, excluding the pan mass. Repeat trials on both sides to reveal any zero bias or sticking.

```bash
python tools/calibrate_workshop.py --measurements path/to/measurements.csv
```

The report includes the signed bias, mean absolute error and root mean square error. When no CSV is supplied, `hardware_comparison` stays null.

## How the robot uses the asset

[Balance v5](../scene.py) imports the actual drilled plate meshes, column, foot, pins and spacers from the XML. The plates move with the robot's beam. Their mass distribution changes the return torque and angular acceleration. The robot mount widens the plate spacing from 17 to 54 mm centre to centre and lengthens the spacers and pins to clear the counterweight. The assembly adds 144.88 g below the 350 g deck. The nominal gravitational restoring stiffness before loading is approximately 0.308 N·m/rad.

The robot needs a range of placement distances. Its 600 mm deck, dial, compliant travel stops, counterweight and captive reference replace the two swinging pans and their fixed load positions. The robot task has its [own dynamics checks](../../../tests/test_balance_physics.py). A physical comparison for the two-pan asset does not establish accuracy for the robot adaptation.

To regenerate the standalone asset with Shapely 2.1.2 in an isolated environment, run `uv run --no-project --with shapely==2.1.2 python tools/build_workshop_balance.py`. The shipped XML is self-contained and normal benchmark runs require no CAD tools.
