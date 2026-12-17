# 03 · Balance

[Task directory](../) · [Watch the Panda](replay.mp4) · [Contact timing before and after](contact.mp4) · [Compare the two rigs](pair.mp4) · [Workshop balance](assets/) · [Physics](scene.py) · [Predictor](predict.py) · [Astra interface](../../examples/astra/balance.py)

> Find the heaviest of the three grey cubes. Place it on the right so the balance stays level after release, including any announced movement of the reference.

| [The Panda tests a cube](replay.mp4) | Reading the needle |
| --- | --- |
| ![Panda above a balance with the left side down](studio.png) | ![The needle indicates a deficit on the right](detail.png) |

**What changes between two identical views?** Watch [probe 3 in the comparison video](pair.mp4). Placing cube 2 at 90 mm gives +4.17° in A and +0.13° in B after 320 ms. The cube masses match exactly. An internal weight sits on opposite sides of the pivot. When the 100 g reference moves from 240 to 204 mm, the controller places cube 2 at **64 mm** in A and **81 mm** in B. Both pass. Reusing the same placement across the pair fails.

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
reasoning-bench run --task balance --level 1 --policy predict --live
reasoning-bench run --task balance --level 4 --policy predict --live

# The following commands use a signed-in Codex CLI.
sh examples/astra/run.sh --task balance --level 4 --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
```

Balance v4 starts the swing at the first positive load on the mat. Replay older runs using the checkout that produced them, such as [0.9.0 for Balance v3](https://github.com/asim-group/reasoning_bench/tree/1e87b7a0e149e84566f835126adc314e94eb678e), [0.8.0 for Balance v2](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db) or [0.7.0 for Balance v1](https://github.com/asim-group/reasoning_bench/tree/066667990efdbec3fe93855081743b6872c219cb).

The smoke split runs both variants. Each call to Astra chooses one action. It receives prior probe readings and the current frame by default. Camera-only mode sends the ordered probe images without numeric angles. Space pauses the viewer. Esc hides it and lets evaluation continue.

## Four levels on one rig

| Level | Available experiments | Change to predict | What it tests |
| --- | --- | --- | --- |
| **1 · Discrete** | 3 probes, 1.20 s each. Use the 80, 160 or 240 mm marks. | The cubes weigh 100, 200 and 300 g in shuffled order. The reference stays at 240 mm. | Choose an informative test and remember which cube produced the response. |
| **2 · Unknown mass** | 4 probes, 0.80 s each. Choose any integer from 50 to 250 mm. | Three unknown masses, from 55 to 398 g across episodes. The reference stays at 240 mm. | Estimate how heavy the winner is and choose a lever arm to the nearest millimetre. |
| **3 · Moving reference** | 5 probes, 0.48 s each. Same distance range. | The pendulum mass and damping vary between pairs. Only after commitment does the reference move inward to the announced 180–218 mm position. | Predict the result of a configuration the agent cannot test directly. |
| **4 · Hidden ballast** | 6 probes, 0.32 s each. Same distance range. | Level 3 plus a hidden 40 g weight offset 45–74 mm left or right. Paired episodes have **identical cube masses and order**. | Separate a constant bias from the cube's effect by changing where the same cube is tested. |

The initial beam is held level. Within each pair, the starting camera frames and public settings match. Levels 1–3 exchange the heaviest cube with a different one. Level 4 reverses the internal weight's offset. The [generator](layout.py) has 10 dev pairs and 30 test pairs per level. Level 1 repeats the six possible orders with small damping changes. To check for memorization, evaluate with fresh private seeds using `--seeds` and reset policy memory for every episode.

## Policy interface

The [policy API](../../docs/policies.md#balance) accepts one string per decision. Cube IDs 0, 1 and 2 follow their **original table positions**, left to right. Distances measure from the pivot to the centre of the cube on the right.

| Example action | Effect |
| --- | --- |
| `probe 1 80` | Temporarily test cube 1 at 80 mm. Observe it on the freely moving beam. The arm returns it before the next experiment. |
| `place 2 81` | Commit to cube 2 at 81 mm on levels 2–4. The reference moves if scheduled. Release and score the placement. |
| `stop` | End the attempt without a placement. |

Every observation includes the prompt, instructions, step, remaining actions, gripper XYZ and jaw opening in metres, and arm joint state when available. The following fields describe the balance and the last experiment.

| Field | Meaning |
| --- | --- |
| `level`, `rules` | Difficulty and public conditions |
| `distances_mm` | Three legal values on level 1, inclusive bounds otherwise |
| `probes_left`, `probe_window_ms` | Remaining experiments and duration of each observation window |
| `final_reference_mm` | Left reference distance after commitment |
| `needle_deg` | Latest probe only, sampled every 40 ms from first loaded contact and rounded to 0.01°. Positive means right side down. Initially empty. Omitted with `--camera-only`. |
| `rgb` | With `--rgb` or `--camera-only`, a 640 × 640 oblique view at the decision point. The wide arm shot is for spectators. |

Keep your own action history. Cube masses, ballast position, damping, pendulum mass, episode identifiers and solver state are withheld. A new probe after the allowance ends the attempt. A single final placement remains available after the last permitted probe.

**Success** requires the heaviest cube to remain in contact with the mat, the tilt to stay within ±1.5° and angular speed to stay below 1°/s for 600 consecutive milliseconds within 5 seconds of first loaded contact. The gripper is clear and the brake is off. Balancing the 100 g cube at 240 mm fails. Score is the percentage of pairs where **both** variants pass. Report the level, sensing mode, robot, pair score and mean probes.

## Physical model and scope

**Balance v4** uses the moving plates and support from a [two-pan workshop balance](assets/) reconstructed from [dimensioned fabrication drawings](https://lehrerfortbildung-bw.de/u_berufsbezogen/profil/technik/fb1/11_projekt_balkenwaage/material/). [Watch the original geometry respond to a one-gram difference](assets/workshop.mp4). The Panda version replaces both pans with a flat deck for variable placement distances. Its wider yoke contributes 144.88 g to the moving assembly. This is a simulation with estimated material properties. No hardware measurements have been taken.

The [MuJoCo rig](scene.py) uses a 2 ms time step and gravity of 9.81 m/s². The fixed 36 × 18 × 2 cm base sits at (0, 10 cm). A 60 × 7 × 1.5 cm, 350 g beam pivots around Y at 18 cm. A mat with friction coefficient 1.15 and two 4 mm rails support the cubes. Rubber pads and a passive damper near the ±18° stops limit rebound. A 450 g nominal counterweight hangs 6 cm below the pivot. Nominal damping is 0.06 N·m·s/rad. All four 5 cm cubes share one matte material. The three free cubes start 10 cm apart at y = −15 cm.

The [calibration tests](../../tests/test_balance_physics.py) check restoring torque, equilibrium, contact and drift. The pendulum alone gives about 0.265 N·m/rad near zero. The yoke increases this to 0.308 N·m/rad before the reference and test loads. Loaded cubes sit 33.5 mm above the pivot and reduce that restoring effect. With two 100 g loads at 240 mm left and 216 mm right, the beam settles at approximately −5.56°. The indicator follows the simulated beam directly.

### When the beam starts moving

[Watch both revisions at normal speed](contact.mp4). The two recordings align at first contact. The same 100 g cube lands at the 80 mm mark opposite a 100 g reference at 240 mm. This deliberately unbalanced placement makes the delay easy to see.

| Measured interval | Balance v3 | Balance v4 |
| --- | ---: | ---: |
| First loaded contact to first free integration step | 2,430 ms | 2 ms |
| First loaded contact to 1° of tilt | 2,498 ms | 78 ms |

The loading brake holds the beam level while the arm approaches. Previously, it stayed on until the hand returned to its parked pose. Now the first positive normal force between the selected weight and the mat releases the brake for the next MuJoCo step. The arm withdraws while the beam swings. The brake engages again only to reset the rig for the next experiment.

In the [level 1 replay](replay.mp4), the first weight loads the mat at 7.866 s. The beam passes 1° at 7.944 s. The probe window starts at contact, so the first needle reading includes the transient from impact. If a probe ends during withdrawal, simulation pauses for the policy decision. The controller resumes that motion on the next action. The 5 s final scoring window limits how long the beam may take to settle.

### How the arm lifts a weight

The [Panda URDF](../../reasoning_bench/assets/panda/panda.urdf) comes from [Franka Robotics’ Xacro description](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description). It includes seven arm joints and two sliding fingers. [Rebuild the asset](../../reasoning_bench/assets/panda/) to inspect the upstream frames, identified inertia tensors, collision hulls and visual meshes. The [two-pan apparatus](assets/workshop.urdf) is a separate reconstruction of the workshop drawings. The robot task uses an adapted MuJoCo rig with the longer deck.

Astra or another policy chooses the operation, weight and distance. A local [motion controller](control.py) plans a smooth approach, grasp, lift, transfer, slow final descent and release. Inverse kinematics runs on a separate state at 100 Hz. [Joint servos](arm.py) track those targets at 500 Hz with gravity and velocity compensation, torque bounds and two force-limited fingers. The only connection to a weight is contact. Both pads must actually touch the object. A missed grasp or a dropped weight ends the trial.

In the [300 g grasp check](../../docs/baselines/balance-grasp.json), both pads touch at 3.226 s, exert about 12 N each during transport and release at 7.854 s. The 300 g cube loads the mat at 7.862 s and the first free integration step ends at 7.864 s. With pad friction reduced from 1.1 to 0.01, the same movement leaves the weight on the table. Both trajectories stay within the URDF speed and effort ratings. The live viewer shows the measured jaw gap, normal forces and brake status. Replay follows simulation time. While an external agent is thinking, the viewer indicates a pause.

```bash
python tools/check_grasp.py
```

All weights have identical brushed metal housings, rounded edges and a recessed brass plug. The visible shell and its reflection are render geometry. The contact model uses a 50 mm box and a uniform inertia tensor scaled to the trial mass. The robot collides with the weights, tabletop and selected rig surfaces. Self-collision, the printed dial, small fittings and finger deformation are outside this model. Armature, servo tuning, pad friction and contact compliance are estimates. A motorized slide moves the reference and the brake levels the beam between experiments. The choice of grasp trajectory stays with the simulator. The benchmark scores the agent's experiments and predictions.

## Measured results

The local [predictor](predict.py) uses only public numeric readings. It tests the inner mark on level 1. On later levels it ranks early deflections, fits a small-angle pendulum model with a separate impact velocity per drop and predicts the distance that cancels the final moment. On levels 3 and 4 it retests the likely winner at a different distance. The privileged `oracle` can read all physical parameters directly.

| Panda, test split | Pairs solved | Episodes solved | Mean probes | Mean absolute final tilt |
| --- | ---: | ---: | ---: | ---: |
| [Level 1](../../docs/baselines/balance-level-1.json) | 30/30 | 60/60 | 1.67 | 0.188° |
| [Level 2](../../docs/baselines/balance-level-2.json) | 30/30 | 60/60 | 3 | 0.309° |
| [Level 3](../../docs/baselines/balance-level-3.json) | 30/30 | 60/60 | 4 | 0.275° |
| [Level 4](../../docs/baselines/balance-level-4.json) | 30/30 | 60/60 | 4 | 0.216° |
| [Level 4, exact masses but ignores ballast](../../docs/baselines/balance-ignore-trim.json) | 0/30 | 0/60 | 0 | — |

The last row gives a controller the true masses and reference motion but assumes a centered beam. All 60 placements failed to balance. This comparison tests a specific shortcut. It gives no estimate of Astra or VLA performance. A hand-written dynamics model can solve this task, so success alone cannot establish that a policy learned a world model.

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
