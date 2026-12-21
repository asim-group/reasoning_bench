# 03 · Balance

[Task directory](../) · [Watch the Panda](replay.mp4) · [Compare three weights](contact.mp4) · [Compare the two rigs](pair.mp4) · [Workshop balance](assets/) · [Physics](scene.py) · [Predictor](predict.py) · [Astra interface](../../examples/astra/balance.py)

For direct control of each Panda joint, see [Scale Transfer](../lab/#scale-transfer). It uses the workshop balance with a single loose weight and a fixed left reference.

The default Panda uses the URDF palm collider. Add `--palm-profile segmented-v1` to fit contact more closely around the side recesses of the hand. The [palm measurements](../../docs/research/trials/palm-001/) and [Balance checks at two integration steps](../../docs/research/trials/core20-001/) include the remaining sources of error. The profile is recorded for replay.

> Find the heaviest of the three grey cubes. Place it on the right so the balance settles level after release, including any announced movement of the reference.

| [The Panda tests a cube](replay.mp4) | Reading the needle |
| --- | --- |
| ![Panda above a balance with the left side down](studio.png) | ![The needle near level during the second probe](detail.png) |

**What changes between two identical views?** In [probe 3](pair.mp4), cube 2 lands at 110 mm. After 320 ms the needle reads −3.69° in A and −7.54° in B. The cubes have the same masses and order. A hidden weight sits on opposite sides of the pivot. The controller repeats the probe at 140, 170 and 200 mm. When the 100 g reference moves from 240 to 204 mm, the controller places cube 2 at **64 mm** in A and **81 mm** in B. Both pass.

## Run it

After [installation](../../README.md#quick-start), use the [API agent](../../docs/agents.md) to compare models on the same weights. The model picks a weight and distance for each probe and the final placement. Add `--camera-only` to hide the numerical needle readings.

```bash
reasoning-bench run --task balance --level 1 --live \
  --models openrouter/anthropic/claude-sonnet-5.5 openrouter/google/gemini-3.6-flash
```

The local physics predictor and [Astra through the Codex CLI](../../examples/astra/#balance-with-a-panda) are also available.

```bash
source .venv/bin/activate
reasoning-bench describe balance
reasoning-bench check-physics --task balance
reasoning-bench run --task balance --level 1 --policy predict --live
reasoning-bench run --task balance --level 4 --policy predict --live

# The following commands use a signed-in Codex CLI.
sh examples/astra/run.sh --task balance --level 4 --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
```

Balance v5 removes the loading brake and automatic levelling. Scores and trajectories changed. Replay older runs using the checkout that produced them, such as [0.9.1 for Balance v4](https://github.com/asim-group/reasoning_bench/tree/c9f9e8ec7e545d8ea6a3a7acf08cc91f7bc2d0c9), [0.9.0 for Balance v3](https://github.com/asim-group/reasoning_bench/tree/1e87b7a0e149e84566f835126adc314e94eb678e), [0.8.0 for Balance v2](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db) or [0.7.0 for Balance v1](https://github.com/asim-group/reasoning_bench/tree/066667990efdbec3fe93855081743b6872c219cb).

The smoke split runs both variants. Each call to Astra chooses one action. It receives prior probe readings and the current frame by default. Camera-only mode sends the ordered probe images without numeric angles. Space pauses the viewer. Esc hides it and lets evaluation continue.

## Five levels on one rig

| Level | Available experiments | Change to predict | What it tests |
| --- | --- | --- | --- |
| **1 · Discrete** | 3 probes, 1.20 s each. Use the 80, 160 or 240 mm marks. | The cubes weigh 100, 200 and 300 g in shuffled order. The reference stays at 240 mm. | Choose an informative test and remember which cube produced the response. |
| **2 · Unknown mass** | 4 probes, 0.80 s each. Choose any integer from 50 to 250 mm. | Three unknown masses, from 55 to 398 g across episodes. The reference stays at 240 mm. | Estimate how heavy the winner is and choose a lever arm to the nearest millimetre. |
| **3 · Moving reference** | 5 probes, 0.48 s each. Same distance range. | The pendulum mass and damping vary between pairs. Only after commitment does the reference move inward to the announced 180–218 mm position. | Predict the result of a configuration the agent cannot test directly. |
| **4 · Hidden ballast** | 6 probes, 0.32 s each. Same distance range. | Level 3 plus a hidden 40 g weight offset 45–74 mm left or right. Paired episodes have **identical cube masses and order**. | Separate a constant bias from the cube's effect by changing where the same cube is tested. |
| **5 · Close masses** | 6 probes, 0.32 s each. Same distance range. | The two heaviest weights differ by 3, 5, 7 or 10 g. A and B exchange them. The next seed reverses the internal ballast. | Distinguish small changes in acceleration and predict which distance will remain level. |

For level 5, run an even seed and its successor together. For example, seeds 0 and 1 use the same three masses and reference motion. The two A episodes have the same order, as do the two B episodes. Only the internal trim changes between seeds. Each seed is scored as one A/B pair. A lighter cube that balances the beam still fails.

The 100 g reference initially loads the left stop at −18°. Within each pair, the initial visible geometry and public settings match. Levels 1–3 exchange the heaviest cube with a different one. Level 4 reverses the internal weight's offset. The [generator](layout.py) has 10 dev pairs and 30 test pairs per level. Level 1 repeats the six possible orders with small damping changes. To check for memorization, evaluate with fresh private seeds using `--seeds` and reset policy memory for every episode.

## Reading the scale from images

The original `--camera-only` mode withholds the needle trace but keeps arm measurements. On level 4, probing all three cubes at 110 mm and picking the lowest reported wrist height identified the heaviest in [80 of 80 trials](../../docs/research/trials/balance-shortcut-001/balance-shortcut.json). The hand is still withdrawing at the exposure time. Add **`--camera scale`** to remove tool and joint readings from both current and past observations.

| Renderer | Policy view at 640 × 640 |
| --- | --- |
| Default MuJoCo | Orthographic, 680 mm across. The arm is hidden. |
| `--renderer cycles` | Same projection and visibility. Soft lighting, brushed weight shells, rubber mat, wood grain and the original scale markings. |
| `--renderer cycles-lens` | Perspective with the actual moving arm, shadows and a fixed f/11 lens. The hand can obscure the dial and its position can provide a visual timing cue. |

Both Cycles modes require Blender on PATH. The simulation pauses for each exposure. The live spectator window continues to use MuJoCo. Add `--share-reset` to reuse an identical initial exposure when the visible geometry, camera and pose match. Each subsequent image comes from that episode's current pose.

```bash
reasoning-bench run --task balance --level 5 --seeds 0 1 --camera-only --camera scale \
  --policy examples/see_balance.py:Dynamic --out runs/close
reasoning-bench run --task balance --level 5 --seeds 0 1 --camera-only --camera scale \
  --renderer cycles-lens --share-reset --model codex/gpt-6.3-astra \
  --max-calls 7 --timeout 175 --save-frames --live --out runs/close-agent
reasoning-bench replay runs/close-agent
python -m tools.check_balance_camera runs/close-agent
```

The [calibrated visual controller](../../examples/see_balance.py) reads the red stem and fits a damped pendulum model. Use `Dynamic` for the two orthographic cameras or `Perspective` for the lens. The model agent chooses probes and the final placement. The existing Panda controller executes each operation with IK. Report these results separately from direct joint control.

| Level 5 through the perspective camera | After the third test placement |
| --- | --- |
| ![Astra sees three matching weights and the left stop](../../docs/research/trials/balance-close-lens-astra-001/frames/ed496bf2268acc28808fcd91f80566b03b9ee078cfd7d5002aedf09991151fb5.png) | ![The hand lifts clear as the scale swings right](../../docs/research/trials/balance-close-lens-astra-001/frames/8f9f1838603c92c127f44b54ae66f7c91e31125e267889e0cae04e83ea12d258.png) |

These are [Astra's recorded observations](../../docs/research/trials/balance-close-lens-astra-001/camera.json) from seed 0A. On both variants it picked the right weight but set it too far from the pivot. See the [placement comparison](../../docs/research/campaign.md#can-near-equal-loads-be-separated).

## Policy interface

The [policy API](../../docs/policies.md#balance) accepts one string per decision. Cube IDs 0, 1 and 2 follow their **original table positions**, left to right. Distances run along the deck from the pivot to the centre of the cube on the right.

| Example action | Effect |
| --- | --- |
| `probe 1 80` | Temporarily test cube 1 at 80 mm. Observe it on the freely moving beam. The arm returns it before the next experiment. |
| `place 2 81` | Commit to cube 2 at 81 mm on levels 2–5. The reference moves if scheduled. Release and score the placement. |
| `stop` | End the attempt without a placement. |

Every observation includes the prompt, instructions, step and remaining actions. Unless `--camera scale` is set, observations include gripper XYZ, jaw opening in metres and arm joint state when available. The following fields describe the balance and the last experiment.

| Field | Meaning |
| --- | --- |
| `level`, `rules` | Difficulty and public conditions |
| `distances_mm` | Three legal values on level 1, inclusive bounds otherwise |
| `probes_left`, `probe_window_ms` | Remaining experiments and duration of each observation window |
| `final_reference_mm` | Left reference distance after commitment |
| `needle_deg` | Latest probe only, sampled every 40 ms from first loaded contact and rounded to 0.01°. Positive means right side down. Initially empty. Omitted with `--camera-only`. |
| `rgb` | With `--rgb` or `--camera-only`, a 640 × 640 oblique view at the decision point. The wide arm shot is for spectators. |

Keep your own action history. Cube masses, ballast position, damping, pendulum mass, episode identifiers and solver state are withheld. A new probe after the allowance ends the attempt. A single final placement remains available after the last permitted probe.

**Success** requires the heaviest cube to remain in contact with the mat, the tilt to stay within ±1.5° and angular speed to stay below 1°/s for 600 consecutive milliseconds within 5 seconds of first loaded contact. The gripper must be clear throughout that interval. Balancing the 100 g cube at 240 mm fails. Score is the percentage of pairs where **both** variants pass. Report the level, sensing mode, robot, pair score and mean probes.

## Physical model and scope

**Balance v5** uses the moving plates and support from a [two-pan workshop balance](assets/) reconstructed from [dimensioned fabrication drawings](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/material/). [Watch the original geometry respond to a one-gram difference](assets/workshop.mp4). The Panda version replaces both pans with a flat deck for variable placement distances. Its wider yoke contributes 144.88 g to the moving assembly. This is a simulation with estimated material properties. No hardware measurements have been taken.

The [MuJoCo rig](scene.py) uses a 2 ms time step and gravity of 9.81 m/s². The fixed 36 × 18 × 2 cm base sits at (0, 10 cm). A 60 × 7 × 1.5 cm, 350 g beam pivots around Y at 18 cm. A mat with friction coefficient 1.15 and two 4 mm rails support the cubes. The underside of the beam contacts a rounded, compliant pad at either end of its travel, nominally ±18°. The pivot has viscous damping and no software angle limit, motor or centring spring. A 450 g nominal counterweight hangs 6 cm below the pivot. Nominal damping is 0.06 N·m·s/rad. All four 5 cm cubes have the same finish. The three free cubes start 10 cm apart at y = −15 cm.

The [calibration tests](../../tests/test_balance_physics.py) check restoring torque, equilibrium, contact and drift. The pendulum alone gives about 0.265 N·m/rad near zero. The yoke increases this to 0.308 N·m/rad before the reference and test loads. Loaded cubes sit 33.5 mm above the pivot and reduce that restoring effect. With two 100 g loads at 240 mm left and 216 mm right, the beam settles at approximately −5.56°. The indicator follows the simulated beam directly.

### When the beam starts moving

[Watch three Panda placements side by side](contact.mp4). All three trials start with the 100 g reference 240 mm left of the pivot. The robot places each test weight **120 mm to the right**. Time zero is the first positive normal force between the cube and mat.

| Right weight | Time to move 1° after contact | Response | Final support |
| --- | ---: | --- | --- |
| 100 g | Never reaches 1° | The needle stays near −18°. The left pad carries less load. | Left stop, about 0.21 N |
| 200 g | 84 ms | The beam swings through level to +3.97° and settles near 0°. | Both stops clear |
| 300 g | 56 ms | The right side falls to +18°. | Right stop, about 0.32 N |

These are simulation times for the specific [Panda trajectories](../../tools/render_balance_response.py). The arm, contact geometry and release height affect the transient. The video averages the support forces over 40 ms.

The pivot is free throughout the trial. A light cube can reduce the force at the left stop without lifting the beam off it. In the [level 1 replay](replay.mp4), the first 100 g cube lands at 80 mm at 7.986 s. The left reaction falls from 0.78 N to 0.42 N while the needle stays near −18°. The next cube weighs 300 g and lifts the beam at the same mark. The live viewer shows both stop reactions in newtons for spectators. Policies receive no stop forces.

Probe timing begins at contact. A short observation can end while the arm is withdrawing. Simulation pauses for the next policy decision, then the robot finishes withdrawing and allows the loaded beam to settle. It uses the measured cube position and deck angle to retrieve the weight. The reference pulls the freed deck back to the left stop under gravity. The controller never commands the pivot or resets a cube pose.

The viewer reads the displayed needle transform and averages each stop reaction over the preceding 40 ms. The evaluator records the highest summed normal force between the three free cubes and the mat over the entire episode (`peak_mat_normal_n`), plus the largest rolling 20 ms mean (`peak_mat_20ms_n`). The captive reference is attached to a slide and excluded. For continuity with earlier v5 runs, `peak_force_n` still measures the largest **individual contact point** during probe and scoring windows. An impact during withdrawal can fall entirely outside those windows.

### Reproduce the physics check

```bash
reasoning-bench check-physics --task balance
reasoning-bench check-physics --task balance --json
```

The [audit](physics_check.py) starts the deck horizontally without an arm. It compares the initial gravity torque and the final angle with a static moment calculation for seven known loads. It repeats each six-second trial at 2 ms and 1 ms steps. In the [recorded results](../../docs/baselines/balance-physics.json), all 14 settled angles were within 0.021° of the predicted values, including compression at the stops. The largest externally applied pivot torque was 0 N·m. The [contact tests](../../tests/test_balance_physics.py) also remove the stops and check that the beam can swing past 18°. The scene enables MuJoCo's [diagexact](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-flag-diagexact) for contacts away from the pivot.

### How the arm lifts a weight

The [Panda URDF](../../reasoning_bench/assets/panda/panda.urdf) comes from [Franka Robotics’ Xacro description](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description). It includes seven arm joints and two sliding fingers. [Rebuild the asset](../../reasoning_bench/assets/panda/) to inspect the upstream frames, identified inertia tensors, collision hulls and visual meshes. The [two-pan apparatus](assets/workshop.urdf) is a separate reconstruction of the workshop drawings. The robot task uses an adapted MuJoCo rig with the longer deck.

Astra or another policy chooses the operation, weight and distance. A local [motion controller](control.py) plans a smooth approach, grasp, lift, transfer, slow final descent and release. The wrist tilts to align the fingers with the loaded deck. Inverse kinematics runs on a separate state at 100 Hz. [Joint servos](arm.py) track those targets at 500 Hz with gravity and velocity compensation, torque bounds and two force-limited fingers. The only connection to a weight is contact. Both pads must actually touch the object. A missed grasp or a dropped weight ends the trial.

In the [300 g grasp check](../../docs/baselines/balance-grasp.json), both pads touch at 3.226 s, exert about 12 N each during transport and release at 7.974 s. The 300 g cube loads the mat at 7.984 s. With pad friction reduced from 1.1 to 0.01, the same movement leaves the weight on the table. Both trajectories stay within the URDF speed and effort ratings. The live viewer shows the measured jaw gap, finger forces and stop reactions. Replay follows simulation time. While an external agent is thinking, the viewer indicates a pause.

```bash
python tools/check_grasp.py
```

All weights have identical brushed metal housings, rounded edges and a recessed brass plug. The visible shell and its reflection are render geometry. The contact model uses a 50 mm box and a uniform inertia tensor scaled to the trial mass. The robot collides with the weights, tabletop and selected rig surfaces. Self-collision, the printed dial, small fittings and finger deformation are outside this model. Armature, servo tuning, pad friction and contact compliance are estimates. A motorized slide moves the captive reference after commitment on levels 3 and 4. The choice of grasp trajectory stays with the simulator. The benchmark scores the agent's experiments and predictions.

## Measured results

The local [predictor](predict.py) uses the public 25 Hz needle readings. On level 1 it checks whether a cube lifts the left end at the inner mark. On higher levels it ranks deflection at 240 ms and fits a nonlinear pendulum model to the free part of the swing. It retests the likely winner at 150 mm on level 3 and at 140, 170 and 200 mm on levels 4 and 5. The fit uses the published range of ballast offsets to constrain the estimate. The privileged `oracle` can read all physical parameters directly.

| Panda, test split | Pairs solved | Episodes solved | Mean probes | Mean absolute final tilt |
| --- | ---: | ---: | ---: | ---: |
| [Level 1](../../docs/baselines/balance-level-1.json) | 30/30 | 60/60 | 1.67 | 0.2936° |
| [Level 2](../../docs/baselines/balance-level-2.json) | 30/30 | 60/60 | 3 | 0.2740° |
| [Level 3](../../docs/baselines/balance-level-3.json) | 30/30 | 60/60 | 4 | 0.3185° |
| [Level 4](../../docs/baselines/balance-level-4.json) | 26/30 | 56/60 | 6 | 0.7073° |
| [Level 4, exact masses but ignores ballast](../../docs/baselines/balance-ignore-trim.json) | 0/30 | 0/60 | 0 | — |

The predictor missed the balance tolerance in four level 4 episodes. The last row gives a controller the true masses and reference motion but assumes a centered beam. All 60 placements failed to balance. This comparison tests a specific shortcut. It gives no estimate of Astra or VLA performance. A hand-written dynamics model can solve this task, so success alone cannot establish that a policy learned a world model.

```bash
for level in 1 2 3 4; do
  reasoning-bench run --task balance --level "$level" --policy predict --split test --out "runs/balance-$level"
  reasoning-bench replay "runs/balance-$level"
done
python tools/check_balance.py --split test
python tools/calibrate_workshop.py
python -m unittest tests.test_balance_physics tests.test_balance_timing tests.test_workshop
```

For related research on estimating hidden physical properties from interactions with visually identical objects, see [Chen et al., *Same Look, Different Physics*](https://arxiv.org/abs/2612.07122). The balance, paired interventions and measurements above are specific to Reasoning Bench.
