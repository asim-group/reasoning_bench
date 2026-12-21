# Panda manipulation lab

[Task directory](../) · [Watch Twin Pin](twin-pin.mp4) · [Watch all 50 joint commands](beam-50.mp4) · [Joint-control results](../../docs/baselines/lab/seed-2/) · [Design loop](#design-loop)

The 16 core lab tasks and twelve paired experiments share one [Franka Panda URDF](../../reasoning_bench/assets/panda/panda.urdf), seven driven arm joints and two driven fingers. Each task has three levels. A seed selects geometry, masses, target positions or order. Core lab tasks score individual episodes. Experiments score complete groups of matched episodes.

[Inspect all 16 default camera views and joint replays](../../docs/research/trials/core20-001/). To compare the default URDF palm with a [closer fit to the visible hand](../../docs/research/trials/palm-001/), add `--palm-profile segmented-v1` on any core lab task or Planar Scale Transfer (seeds 144 and above). This changes the palm's contact surface only. Report results separately for each profile.

## Run one task

Use the [installation instructions](../../README.md#quick-start) first. The reference plan is privileged and runs locally.

```bash
reasoning-bench list
reasoning-bench describe cantilever
reasoning-bench run --task cantilever --level 3 --policy reference --seeds 0 1 2 --live
```

With a signed-in Codex CLI, run Astra or substitute a vision model from the [API providers](../../docs/agents.md). To keep the images that the agent actually saw, use `--save-frames`. Inference pauses physics. Space pauses the viewer and Esc hides it.

```bash
reasoning-bench run --task friction-lift --level 3 --model codex/gpt-6.3-astra \
  --max-calls 8 --save-frames --out runs/probe --live
reasoning-bench transcript runs/probe
reasoning-bench replay runs/probe --video runs/probe.mp4
reasoning-bench run --task twin-pin --level 3 --interface joints \
  --model codex/gpt-6.3-astra --max-calls 8 --live
```

### Direct commands by joint name

For a Panda servo model, `--named-joints` requests each target under its URDF joint name. Every command must include `panda_joint1` through `panda_joint7` in radians, `opening_mm` and `duration_ms`. The default remains a nine-number vector. The two formats provide the same sensor data, limits and local Jacobian. Neither provides IK targets.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --named-joints \
  --camera-only --seeds 64 65 --model codex/gpt-6.3-astra --max-calls 16 \
  --save-frames --live --out runs/named-spring
reasoning-bench replay runs/named-spring
```

The [decoder](named_joints.py) orders each object by joint name. A missing, extra or out-of-range value rejects the entire batch before movement. The episode saves the original reply, its position in the action history and the motor vectors that actually ran. Replay reconstructs the batches from those fields and compares the resulting trajectory and outcome. Report named and vector trials separately.

## Panda speed limits

Use `--rated-joints` for a new Panda Lab evaluation. It applies to all 16 core Lab tasks and the paired experiments. A path that would move too quickly is stretched in time while retaining the same target angles. At each physics step the evaluator also checks the actual velocity of every joint, including the fingers. Exceeding a limit ends the episode with `speed_limit`. The peak speed ratio in the episode is dimensionless. A value of 1 represents the limit.

| Joints | Velocity limit |
| --- | ---: |
| 1–4 | 2.175 rad/s |
| 5–7 | 2.61 rad/s |
| Each finger | 0.2 m/s |

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --rated-joints --seeds 80 81 84 85 --policy examples/bayonet.py:RimLoad \
  --out runs/rated-bayonet
reasoning-bench replay runs/rated-bayonet
```

The manifest, episodes and summary store `panda-rated-v1` when requested. Replay restores that profile. Existing Flywheel seeds from 24 already have these limits built in. Other untagged records keep their original clock, which can exceed the nominal speeds. Score the two profiles separately. A short contact can also push a finger over its rating while the target is stationary. Check integration-step sensitivity before drawing conclusions about hardware.

## Scale Transfer

| Locate the left weight and the loose cube | Align the cube with the rising deck |
| --- | --- |
| ![Reset from the wide workshop camera](../../docs/research/trials/scale-transfer-cycles-001/scale-transfer-0000/observation-0-0.png) | ![The tilted gripper just before opening](../../docs/research/trials/scale-transfer-cycles-001/scale-transfer-0000/observation-16-1.png) |

These are two of the [recorded Cycles inputs](../../docs/research/trials/scale-transfer-cycles-001/) to the example controller. The first camera sees the whole scale. The second looks along the landing zone. The wrist can block it during pickup. The release happens between frames.

Move a single 50 mm cube onto the [Balance fixture](../balance/assets/) with the [Panda arm](../../reasoning_bench/assets/panda/panda.urdf). The left 100 g reference is bolted in place. The loose weight is 120 or 200 g. Level 1 gives the reference distance and allows 6° of pitch. Level 2 reduces this to 3°. On level 3 read the distance from RGB and finish within 1.5° of level, or 0.6° for [Planar](#planar).

The agent controls seven absolute joint angles, aperture and duration. It receives two perspective views, joint readings, fingertip pose, the local Jacobian and the pad force history. The seed, cube position, true load and angle are hidden. The reset uses IK. During the episode the harness supplies no IK waypoints, grasp or placement actions. The [example controller](../../examples/scale_transfer.py) computes its own joint corrections by damped least squares. The arm is speed limited and the two fingers are coupled.

| Level 3 seeds | Hidden variation at each reference position | Score |
| --- | --- | --- |
| 0–15 | Two masses, centered contents | Both placements in each adjacent pair |
| 16–47 | Both masses crossed with a center of mass 7 mm left or right | All four placements per group starting at a multiple of four |
| 48–79 | Same loads as 16–47, plus pitch moment readings at 0.001 N m resolution | All four placements per group |
| 80–143 | Gimbal. Two masses crossed with a 7 mm offset in one of four directions, ±X or ±Y | All eight placements per reference mark |
| 144 and up | Planar. Two masses crossed with four offsets that vary in both X and Y | All eight placements per reference mark and camera mount |

Run each condition separately. Partial groups earn zero. The first command runs a vision and touch controller. The second runs the signed-in Astra client live. Add `--renderer cycles` with Blender on PATH for the f/11 workshop cameras.

```bash
reasoning-bench run --task scale-transfer --level 3 --interface servo --camera-only \
  --policy examples/scale_transfer.py:Policy --seeds 0 1 --out runs/scale-lift
reasoning-bench run --task scale-transfer --level 3 --interface servo --camera-only \
  --named-joints --model codex/gpt-6.3-astra --seeds 16 17 18 19 \
  --max-calls 16 --save-frames --live --out runs/scale-offset-astra
reasoning-bench replay runs/scale-offset-astra
```

Try `EarlyTraction` on seeds 16–47 and `Moment` on 48–79. The former compares the two finger loads during a low lift. The latter uses the sign of the measured pitch moment. The same total weight can require placements 14 mm apart when kept in the starting orientation. Turning the cube can change that relationship. A [quarter turn](../../docs/research/trials/scale-transfer-audit-001/scale-quarter-turn.json) solved both signs at one reference setting.

**Physical scoring** runs every millisecond. Carry the cube above 100 mm with at least 0.5 N per pad for 50 ms. Keep the arm clear of the bench and instrument. Release over the right mat with a positive lowest-corner gap of at most 6 mm. Loading the beam before release, touching the cube again, rail support or a 20 ms mean normal force of 5 N or more ends the attempt. Withdraw to 340 mm with an opening of at least 60 mm. Within six seconds of landing, hold the angle inside tolerance and speed below 1°/s for 600 consecutive milliseconds. The simulator continues passive settling after withdrawal.

### Gimbal

The deck also rolls about its long axis. Placing the cube at the correct distance can still leave the deck tilted sideways. Hold roll within 0.75° and roll speed below 1°/s throughout the same 600 ms as pitch. A third camera looks along the beam. The teal stripe moves with the deck.

| Wrist turned during weighing, −0.34° roll | Same load without the turn, +5.00° roll |
| --- | --- |
| ![End view with the weight offset compensated](../../docs/research/trials/gimbal-probe-001/scale-transfer-0081/observation-20-2.png) | ![End view with the beam at its roll stop](../../docs/research/trials/gimbal-still-001/scale-transfer-0081/observation-20-2.png) |

These are policy inputs after 20 commands on seed 81, while the scale is still settling. The example uses the wrist moment before and after a 30° turn to estimate the hidden offset. Substitute `NoProbe` to hold the wrist still or `ReverseY` to reverse the lateral correction. For a live agent use `--named-joints --model codex/gpt-6.3-astra --max-calls 16 --live` in place of the policy flag and its value.

```bash
reasoning-bench run --task scale-transfer --level 3 --interface servo --camera-only \
  --policy examples/scale_transfer.py:Gimbal --seeds 80 81 82 83 84 85 86 87 \
  --save-frames --out runs/gimbal
reasoning-bench replay runs/gimbal
python -m tools.check_gimbal_optics --stage saved --saved-run runs/gimbal --out runs/end-view
```

### Planar

| Find the reference | Align before release | Watch the deck roll |
| --- | --- | --- |
| ![Wide camera showing both plugs](../../docs/research/trials/planar-cycles-002/scale-transfer-0144/observation-0-0.png) | ![The lower corner approaching the mat](../../docs/research/trials/planar-cycles-002/scale-transfer-0144/observation-18-1.png) | ![End camera after opening the fingers](../../docs/research/trials/planar-cycles-002/scale-transfer-0144/observation-20-2.png) |

These are [actual Cycles inputs](../../docs/research/trials/planar-cycles-002/scale-transfer-0144/) on seed 144 at reset and after commands 18 and 20. Both weights use the same brushed metal finish. The end view shows the deck before the six-second check finishes.

The cube looks the same at every mass and offset. Four vertical sections of different densities put its center of mass between 1.5 and 6 mm off center **along each axis**. Both signs and distances matter. The hand reports one component of the moment. The [example controller](../../examples/scale_transfer.py) weighs the cube, turns it 90° in the air, reads the moment again and turns back. It computes its own joint targets. An agent can choose any valid strategy.

On level 3 keep pitch within **0.6°** and roll within **0.45°**. On levels 1 and 2 the roll limit is 0.75°. At every level the arm must be clear and both angular speeds must remain below 1°/s throughout the **last 600 ms of the six seconds after landing**. This rejects a beam that briefly looks level during an oscillation. The six seconds are simulated time.

The first 64 seeds (144–207) cover eight reference positions. Add 64 to repeat those loads with the wide camera moved 24 mm sideways and up. Add 128 to either set for another draw of the internal offsets. The signs and magnitudes stay hidden. The known position of the loose cube provides a way to calibrate the camera before reading the left weight.

```bash
reasoning-bench run --task scale-transfer --level 3 --interface servo --camera-only \
  --policy examples/scale_transfer.py:Planar --seeds 144 145 146 147 148 149 150 151 \
  --save-frames --out runs/planar
reasoning-bench replay runs/planar

reasoning-bench run --task scale-transfer --level 3 --interface servo --camera-only \
  --named-joints --model codex/gpt-6.3-astra --renderer cycles --live \
  --seeds 208 209 210 211 212 213 214 215 --max-calls 16 --save-frames --out runs/planar-astra
```

The second command uses the signed-in Codex CLI and requires Blender on PATH. Omit `--renderer cycles` for the faster MuJoCo camera. Compare `PlanarSigns`, which always corrects by 3.75 mm on each axis, and `PlanarFixedCamera`, which assumes the first camera mount. [Read the physical and optical checks](../../docs/research/campaign.md#planar-offsets).

[Measurements, failures and limitations](../../docs/research/campaign.md#scale-transfer) · [Grading code](scale_transfer.py)

## Flywheel

Grip the orange tab between both fingertips and spin the disk. Let go while it is moving. The ivory pointer has to coast to the center of the teal index. The furthest the wrist can drive the disk is 50° from the start, while the target lies 75°, 90° or 105° away in either direction. A second touch after 20 ms of separation ends the attempt. The only way to cover the remaining angle is to leave the wheel with enough angular velocity.

The Panda has 12 direct motor commands. It receives two simultaneous 512 × 512 RGB views, joint readings, the local tool Jacobian and rounded fingertip forces and impulses. The model sees the possible bearing parameters. It has to read the target and infer how the installed wheel reacts. The arm starts clear of the wheel. The evaluator withholds the wheel angle, velocity, seed and inertia.

| Seeds | Change inside each visually matched pair |
| --- | --- |
| 0–11 | Inertia doubles between the rotors. Viscous drag stays constant. |
| 12–23 | The lighter rotor has more drag. Equal angular impulses now produce different final angles. |
| **24–35, default** | The same bearings as 12–23, with time scaling across the full path and a measured speed limit at each integration step. |
| 36–59 | Four hidden combinations of drag and inertia at each mark. The two cameras move to a new fixed mount and the pointer can start on either side of the disk. |
| 60–83 | The same four bearings per layout with a constant error in the yaw sensor. The physics is unchanged. |
| 84–107 and 108–131 | Repeats of 36–59 with finger sliding friction set to 1.05 and 1.15 respectively. The nominal value is 1.10. |

Run each group separately. Both members of a pair must succeed on seeds 0–35. From seed 36, a layout earns credit only if **all four bearings** succeed. Each set begins at a multiple of four. The [example policy](../../examples/flywheel.py) reads the index from the first RGB image and measures the load during a short wrist motion. It uses calibrated joint angles. Use `Gentle` for the rated condition. The earlier `Policy` and its fixed-timing control `Fixed` use a faster probe. Seeds 0–23 preserve the earlier controller for comparison and can exceed the nominal speed limits.

```bash
reasoning-bench run --task flywheel --level 3 --interface servo --camera-only \
  --seeds 24 25 --policy examples/flywheel.py:Gentle --out runs/wheel
reasoning-bench replay runs/wheel

reasoning-bench run --task flywheel --level 3 --interface servo --camera-only \
  --named-joints --seeds 24 25 --model codex/gpt-6.3-astra --max-calls 12 \
  --renderer cycles --save-frames --live --out runs/wheel-agent
```

Cycles uses local Blender. The side camera looks from +X, with +Y to the right. The disk has a brushed finish, a matte scale and a molded grip. The small bevels and surface grain are visual details. MuJoCo uses cylinders and a rectangular grip.

### Reading the pointer and measuring drag

From seed 36 the same teal mark can require opposite turns. The controller must locate the ivory pointer too. The oblique cameras look toward the spindle from the front left and rear right. A short acceleration tests the inertia. A longer sweep makes the effect of drag visible in `pad_history`. The `yaw_impulse_mnms` field integrates the angular impulse delivered by both pads about their midpoint, along world Z, over the complete command. A reading of 1 represents 0.001 N·m·s. The sensor uses contact forces and moments. It has no access to the bearing parameters.

On seeds 60–83 a simulated zero offset of up to ±1 mN·m accumulates throughout each command, including settling and free space. The `Reverse` controller subtracts the readings from two sweeps of equal duration in opposite directions. The original `Twist` controller takes one sweep. Both retain the same 12-command budget.

The `Grip` controller uses only vertical force and normal impulse to identify the bearing. It loosens the fingers during a reversal and then closes them again before launch. Compare `Grip` and `Reverse` on 36–39, 84–87 and 108–111 to test whether changes in fingertip material affect their estimates. These coefficients are simulated perturbations. No fingertip samples were measured.

```bash
reasoning-bench run --task flywheel --level 3 --interface servo --camera-only \
  --seeds 36 37 38 39 --policy examples/flywheel.py:Twist --out runs/independent
reasoning-bench run --task flywheel --level 3 --interface servo --camera-only \
  --seeds 60 61 62 63 --policy examples/flywheel.py:Reverse --out runs/offset
```

After the fingers open to at least 52 mm and the tool rises to 180 mm, the evaluator advances MuJoCo for up to 15 simulated seconds. The disk must remain below 2°/s and inside the target for 250 ms. Levels 1, 2 and 3 allow errors of 10°, 5° and 2.5°. The unwrapped angle and the predicted final angle must both qualify. For an ideal viscous bearing the remaining rotation is the current speed multiplied by inertia divided by drag. The prediction checks for overshoot and never sets the simulated pose. Real bearing friction and contact compliance still need measurement.

## Bayonet

Grip the orange tab, push the plug down against a spring, turn it until both silver pins sit under the **teal** recesses, then let the spring lift them into place. Open the jaws and withdraw. The two sockets below are mechanically identical. The correct turn changes with the teal marking.

| Seed 32 · farther recess | Seed 33 · nearer recess |
| --- | --- |
| ![Teal near the far end of the track](../../docs/research/trials/bayonet-cycles-choice-001/bayonet-0032/observation-0-0.png) | ![Teal beside the entrance](../../docs/research/trials/bayonet-cycles-choice-001/bayonet-0033/observation-0-0.png) |

The [Panda](../../reasoning_bench/assets/panda/panda.urdf) gets the task prompt, two RGB views, joint feedback, a local Jacobian and finger loads. It has 16 commands. Each specifies seven absolute joint angles in radians, jaw opening in mm and a duration of 100–5,000 ms. No IK targets or plug coordinates are supplied during the motion. The initial tab dimensions and location appear in the prompt.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 32 33 --model codex/gpt-6.3-astra --max-calls 16 --save-frames --live --out runs/bayonet-astra
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 32 33 --policy examples/bayonet.py:Policy --save-frames --out runs/bayonet
reasoning-bench replay runs/bayonet
python -m tools.audit_bayonet runs/bayonet --out runs/bayonet-swap.json
```

Add `--renderer cycles` for ray-traced views with Blender. The [calibrated visual controller](../../examples/bayonet.py) reads both teal arcs in the initial image, then executes eight joint commands. The audit swaps only the reset image between paired trials and reruns the resulting commands at two integration steps.

| Seeds | Physical setup |
| --- | --- |
| 0–7 | Opposite 45° turns, with four spring rates across pairs |
| 8–31 | Opposite turns of 33°, 37°, 41°, 49°, 53° or 57°. A hard stop can guide the pins into place. |
| 32–63, default 32–33 | Two recesses per pin, separated by 20°. The same hardware demands different turns. Loading a silver recess ends the attempt. |
| 64–87 | Choose between a shallow teal seat and a deeper silver seat using the measured response of a hidden spring. |
| 88–95 | Keep every 5 ms mean seating load below 6 N, including the initial contact. |
| 96–127 | Pass two covered gates before setting the seating load. Both gates independently block high or low pins. |
| 128–159 | Small steel ledges ahead of the gates obstruct a direct change of height. The budget increases to 20 commands. |
| 160–223 | Each consecutive pair repeats the same guide and spring with different fingertip sliding friction. |
| 224–287 | A removable insert sets the second gate height and extends the underside of one marked seat by 4 mm. |
| From 288 | Handle the same type of insert under limits on axial force and torque during the turn. |

The pins need at least 10.5 mm of downward travel to clear the lip. The plug has 14 mm of stroke. Only the fingertips may touch the tab. A red stop strike or contact with the housing ends the trial. Each pin must bear more than 0.05 N on its target while the hand is clear, the opening is at least 45 mm and the tip is at least 180 mm high. Maintain the seat for 250 ms. Levels 1–3 specify nominal angular tolerances of 3°, 2.5° and 2°. The physical fit is tighter at every level. Report the seed family and fraction of complete pairs solved.

[Mechanism](bayonet.py) · [Contact rules](bayonet_trace.py) · [Shortcut tests and physics checks](../../docs/research/campaign.md#bayonet)

### Spring load and covered gates

Starting at seed 64, **both seat colours are usable**. Pick the one that produces a combined vertical force of **1.86 ± 0.15 N** across the two pins. A 150 g plug pushes up with about 0.788 N after gravity at zero displacement. An additional millimetre of compression adds either 0.126 or 0.238 N. The corresponding seats hold the plug down by 8.5 or 4.5 mm. The first normal load above 0.05 N on a flat seat underside commits the choice. Either pin can trigger it. A rim graze leaves the choice open. Loading the other seat after committing ends the attempt.

| Oblique view before probing | Same coupling under compression |
| --- | --- |
| ![Teal and silver seats on the spring fixture](../../docs/research/trials/bayonet-load-cycles-001/bayonet-0064/observation-0-0.png) | ![Panda pressing the tab before choosing a seat](../../docs/research/trials/bayonet-load-cycles-001/bayonet-0064/observation-4-0.png) |

These are Cycles observations delivered to the controller. The agent sees fingertip forces rounded to 0.1 N and impulses to 0.01 N s. It receives no spring identifier or seat force. The evaluator measures support along world Z, separately on each pin, and rejects more than 0.02 N of other supporting contact. After withdrawal the final angle must stay within 1°, 0.6° or 0.4° at levels 1–3. The 250 ms hold still applies.

Run each family separately. Use complete groups of eight for the gate experiments to cover all four gate arrangements with both springs.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 64 65 --model codex/gpt-6.3-astra --save-frames --live --out runs/spring-astra
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 64 65 --policy examples/bayonet.py:Load --save-frames --out runs/spring
python -m tools.audit_bayonet_load runs/spring --out runs/touch.json
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 88 89 --policy examples/bayonet.py:Gentle --live --out runs/fragile
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 128 129 130 131 132 133 134 135 --policy examples/bayonet.py:Ledge \
  --save-frames --live --out runs/ledge
reasoning-bench replay runs/ledge
```

In the [covered guide](bayonet_load.py), a gate rising from the base lets the pins pass high. A gate hanging from the roof forces a lower path. The first design uses gates at 11° and 31°. Use `examples/bayonet.py:Interlock` there. The second uses gates at 17° and 44° with 0.8 mm ledges 4.5° before them. The `Ledge` controller tests each obstruction with a small turn. If resistance rises, it reverses before changing height. These baselines are calibrated to the fixture and the two camera positions.

For seeds from 128, add `--renderer cycles-machined` to send the policy two ray-traced views of a continuous metal guard. The four internal gate blocks remain active in MuJoCo. Blender omits them from the optical scene to prevent indirect lighting from revealing the configuration before motion. The [camera comparison](../../docs/research/campaign.md#enclosed-guide-cameras) covers reset and the first press.

Use `--renderer cycles-molded` for the same views with a rounded resin grip, ribbed pad shading and brushed metal fingers. The grip keeps its 28 × 36 × 38 mm exterior dimensions. Its visible edges have a 2.25 mm radius. The contact model still uses flat faces and square edges. Add depth of field by choosing `--renderer cycles-lens` instead. For Bayonet this keeps the molded finish, matches the surroundings in both cameras and uses a fixed f/7.1 aperture. All Cycles modes require local Blender.

| Before turning | Under compression |
| --- | --- |
| ![Molded orange grip and enclosed guides](../../docs/research/trials/bayonet-ledge-molded-001/bayonet-0128/observation-0-0.png) | ![Panda pads pressing the grip](../../docs/research/trials/bayonet-ledge-molded-001/bayonet-0128/observation-4-1.png) |

### Fingertip friction

Run groups of 16 starting at 160. Each block crosses two pad materials with all four gate arrangements and both spring rates. In each pair the only physical change is the sliding coefficient at both pads, 0.7 or 1.1 in shuffled order. The coefficient is hidden. These are synthetic values for a sensitivity test. They have no measured correspondence to a particular rubber compound.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 160 161 --model codex/gpt-6.3-astra --named-joints --max-calls 20 \
  --renderer cycles-machined --save-frames --live --out runs/grip-astra
reasoning-bench replay runs/grip-astra
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 \
  --policy examples/bayonet.py:PressSweep --out runs/grip-control
```

Compare four controllers on the same seeds. `Sweep` always traverses the gates with the same motion. `PressSweep` chooses a trajectory from the initial press. `Ledge` checks each gate separately. `Clearance` also adjusts crossing height, final angle and release depth to reduce contact loads. See the [control experiments](../../docs/research/campaign.md#can-the-gripper-follow-the-guide-passively) before interpreting a successful trial as evidence of spatial reasoning.

### Keyed cartridge

The second gate and the lower 4 mm of one seat belong to the same fixed insert. When the pins must go **over** the second gate, the deeper seat lies below the teal mark. When they must go **under**, it lies below the silver mark. Both marks have the same visible height. The instruction gives this relationship to every actor.

The agent needs two pieces of information. The spring response during the initial press determines the required depth. The reaction further along the turn reveals where to find that depth. Prematurely lifting onto the wrong flat face commits the choice. MuJoCo measures the final vertical support at each pin.

Adjacent seeds from 224 keep the spring, pad friction, first gate and exterior fixed. The second gate and its linked seat change together. Use a group of 16 for all four gate patterns, two spring rates and two materials. Report both the episode success rate and the fraction of complete pairs solved.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 224 225 --model codex/gpt-6.3-astra --named-joints --max-calls 20 \
  --renderer cycles-molded --save-frames --live --out runs/cartridge-astra
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 224 225 226 227 --policy examples/bayonet.py:Cartridge \
  --save-frames --out runs/cartridge
reasoning-bench replay runs/cartridge
```

Compare `Cartridge` with `Clearance` to test use of the second probe in seat selection. They use the same gate maneuvers. `PressSweep` ignores all observations after the initial press. The [paired controls](../../docs/research/campaign.md#linking-a-hidden-gate-to-the-final-seat) describe the differences.

### Guide force and torque

Seeds 288–351 repeat the fixtures from 224–287 with an additional handling specification. At every simulation step the evaluator combines the pin reactions at the gates, ledges and ceiling. Over each rolling 20 ms window, the signed mean along the spindle must remain within **±12 N**. The signed mean torque about that axis must remain within **±0.42 N·m**. The latter corresponds to a total tangential load of 12 N at a 35 mm radius. An axial overload ends the attempt with `guide_axial`. A torque overload gives `guide_torque`. The two peak magnitudes appear under `lock.guide` after the trial.

The limits come from a [simulated contact study](../../docs/research/campaign.md#guide-loading-during-the-turn). They do not predict damage to real hardware. The controller receives the same rounded pad readings and camera views as in the cartridge task. It cannot read the internal load gauge.

On the mirrored fixture, the tab can pull down on one pad while the other pad loses contact. The `TwoPads` baseline checks for this case before interpreting a high normal force as a blocked guide. It shares all other commands and thresholds with `Cartridge`. This rule was calibrated on seed 323.

```bash
reasoning-bench run --task bayonet --level 3 --interface servo --camera-only \
  --seeds 288 289 --model codex/gpt-6.3-astra --named-joints --max-calls 20 \
  --renderer cycles-lens --save-frames --live --out runs/guide-astra
reasoning-bench replay runs/guide-astra
python -m tools.audit_bayonet_wrench runs/guide-astra --seeds 288 289 --out runs/guide-loads.csv
```

## Reversing Rail

The Panda can touch only the orange handle on the rear rail. The goal is to deliver the blue carriage on the front rail to the teal mark and leave its suspended load still. A hidden transmission moves the carriage in the same or opposite direction at 0.8, 1 or 1.25 times the handle displacement. The two sides of each pair share the target, gain magnitude, suspended load and starting images. Both have to pass.

| After the same 12 mm motion to the right | |
| --- | --- |
| ![Blue carriage moves left of centre](../../docs/research/trials/rail-control-001/reversing-rail-0000/observation-4-1.png) | ![Blue carriage moves right of centre](../../docs/research/trials/rail-control-001/reversing-rail-0001/observation-4-1.png) |

The blue carriage moves ±12.12 mm on this pair. Both sides report the same arm and pad readings after the probe. For a target at +85 mm, one requires the wrist near −85 mm and the other near +85 mm. The first command that ends after contact with at least 45 mm jaw opening and tip height at least 165 mm commits the delivery. A failed delivery ends the trial.

| Level | Position tolerance | Swing limit | Time from contact through the 250 ms hold |
| --- | --- | --- | --- |
| 1 | 6 mm | 3° | 4,500 ms |
| 2 | 4 mm | 1.8° | 3,000 ms |
| 3 | 2.5 mm | 1° | 2,450 ms |

The actor gets two RGB views, language, joint and gripper state, a local Jacobian and coarse contact readings. Each of up to 16 commands contains seven absolute Panda angles, jaw gap and duration. The optional paired side views are 40 ms apart. Seeds 0–1 use a fixed target and 1:1 gearing. Seeds 2–31 vary the target side, distance, gearing and internal insert position.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --model codex/gpt-6.3-astra --motion-pair --seeds 0 1 --max-calls 16 \
  --save-frames --out runs/rail-astra --live
reasoning-bench replay runs/rail-astra
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --policy examples/reversing_rail.py:Gentle --seeds 0 1 2 3 4 5 6 7 --out runs/rail-glide
```

**Slotted drive.** Seeds 32–63 repeat the targets, gearing and loads of 0–31 with an 8 mm slot. A drive pin starts at the centre. The rear handle can now move while the front carriage stands still. Reversing direction can take another 8 mm of travel at the output before the opposite face engages. Both sliders must stay below 5 mm/s through the final hold. Score this setting separately.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --policy examples/reversing_rail.py:Slotted --seeds 32 33 34 35 36 37 38 39 \
  --save-frames --out runs/rail-slot
reasoning-bench replay runs/rail-slot
```

[Mechanics and controls](../../docs/research/campaign.md#reversing-rail) · [Task source](reversing_rail.py) · [Image controllers](../../examples/reversing_rail.py)

### Shuttle

Seeds 64–95 require an outbound visit and a return. Read the arrow on the left of the ruler to find the handle direction for rightward travel. Locate the amber index from RGB. Centre the blue carriage over that 10 mm strip for 100 continuous milliseconds and then deliver it to the teal target. A red collar stops the carriage 3 mm beyond the goal. The contact deadlines for levels 1–3 are 6,000, 4,800 and 3,800 ms.

| After visiting the index | Short return clearance | Long return clearance |
| --- | --- | --- |
| ![Matched carriage on the amber mark](../../docs/research/trials/rail-shuttle-001/reversing-rail-0064/observation-4-1.png) | ![Carriage has moved off the mark](../../docs/research/trials/rail-shuttle-001/reversing-rail-0064/observation-5-1.png) | ![Carriage remains over the mark](../../docs/research/trials/rail-shuttle-001/reversing-rail-0065/observation-5-1.png) |

These twins have the same gearing. The pin starts with 4 mm of travel to the left and either 2 or 8 mm to the right. After pushing left the pin can move 6 or 12 mm before loading the opposite face. The example controller reads the index, measures how much the carriage moves on reversal and changes the pause, endpoint and braking time. A different first probe can expose the clearance earlier.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --policy examples/rail_shuttle.py:Policy --seeds 64 65 66 67 \
  --save-frames --out runs/shuttle
reasoning-bench replay runs/shuttle
python -m tools.audit_shuttle runs/shuttle --out runs/shuttle-evidence.json
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --model codex/gpt-6.3-astra --motion-pair --seeds 64 65 --max-calls 16 \
  --save-frames --out runs/shuttle-astra --live
```

[Shuttle fixture](rail_shuttle.py) · [RGB controller](../../examples/rail_shuttle.py) · [Blind control and image swaps](../../docs/research/campaign.md#shuttle)

### Matched ballast

Seeds 96–127 cross two internal loads with the two clearances. The pendulum weighs 90 g either way. Moving the 74 g insert changes its swing period. Adjacent twins now have the same drive slot. Each group of four holds the arrow, index and goal fixed. The score counts solved pairs and the report also counts groups with all four successes. These trials use a 0.125 ms step. Keep them separate from the original Shuttle results.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --seeds 96 97 98 99 --policy examples/rail_shuttle.py:Swing --save-frames --out runs/ballast
reasoning-bench replay runs/ballast
python -m tools.audit_shuttle runs/ballast --out runs/ballast-check.json
```

The [calibration results](../../docs/research/campaign.md#matched-ballast) include the original visual controller, a second one that reads the red band and a control that uses finger impulses alone. Use seeds 104–127 for transfer.

### Hurdle

The pendulum hangs 26 mm above the table. The orange ridge reaches 27 mm. A level traverse will catch the bottom edge. Swing the entire rectangular load over the ridge and arrest the swing before releasing the carriage. The first contact with the ridge ends the episode. MuJoCo checks contact at 0.125 ms intervals.

| Front view during the crossing | View from above |
| --- | --- |
| ![Lower edge swinging over the ridge](../../docs/research/trials/rail-hurdle-001/hurdle-side.png) | ![Position of the hand and carriage at the crossing](../../docs/research/trials/rail-hurdle-001/hurdle-top.png) |

These Cycles views reconstruct the recorded motion 2.997 seconds after reset, between policy decisions. The policy controls the seven Panda joint targets, finger opening and stroke duration. The calibrated example uses the impulse difference between fingers to choose braking timing. No IK suggestions reach the agent.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --seeds 128 129 --policy examples/rail_shuttle.py:Hurdle --save-frames --out runs/hurdle
reasoning-bench replay runs/hurdle
python -m tools.audit_rail_hurdle runs/hurdle --out runs/hurdle-check.json
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --seeds 128 129 --model codex/gpt-6.3-astra --motion-pair --max-calls 16 \
  --renderer cycles-lens --save-frames --live --out runs/hurdle-astra
```

| Seeds | Physical change |
| --- | --- |
| 128–129 | The calibrated positive drive has a 41 mm hurdle position and two return clearances. |
| 130–131 | Reverse the drive direction. |
| 132–139 | Move only the ridge to 31, 49, 36 or 45 mm. Each position has both clearances. |
| 140–159 | Vary the route, load and ridge together. Feasibility across these layouts remains unverified. |

[Geometry](rail_hurdle.py) · [Crossing, braking and position controls](../../docs/research/campaign.md#hurdle)

### Fitted Panda pads

Add `--fitted-pads` to a Reversing Rail run to use a convex pad shaped around the visible fingertips. It preserves the gripping planes, jaw travel and friction settings of the supplied Panda URDF. Cycles also gives the original fingertip surfaces a matte rubber finish. Both profiles use rigid contact. The fitted pad fills the tread grooves, so fine edge contact remains approximate. The default keeps the original box colliders for reproducible comparisons. Score each profile separately.

```bash
reasoning-bench run --task reversing-rail --interface servo --level 3 --camera-only \
  --policy examples/rail_shuttle.py:Policy --seeds 64 65 66 67 --fitted-pads \
  --save-frames --out runs/shuttle-fitted
reasoning-bench replay runs/shuttle-fitted
python -m tools.audit_rail_pads --out runs/pad-audit.json
```

The [contact audit](../../docs/research/campaign.md#panda-fingertip-contact) uses two archived Astra trajectories on the direct drive. It compares solver contacts with the visible mesh at two integration steps, independently of the Shuttle example.

### Window lighting for both rail tasks

Use `--renderer cycles-window` with Blender on PATH for Reversing Rail or Pendulum Dock. A fixed rear window casts the fixture shadow toward the camera. The two lower-power front sources light the graduation marks and the gripper. The same setup renders the earlier side exposure when `--motion-pair` is active. The original lighting remains available with `--renderer cycles`.

| Original Cycles camera | Window lighting |
| --- | --- |
| ![Front-lit Panda and pendulum](../../docs/research/trials/dock-window-001/original-65-3-current-top.png) | ![Panda with the scale casting a shadow onto the worktop](../../docs/research/trials/dock-window-001/rake-65-3-current-top.png) |
| ![Original rail and brass bar](../../docs/research/trials/dock-window-001/original-65-3-current-side.png) | ![Same probe under the rear window](../../docs/research/trials/dock-window-001/rake-65-3-current-side.png) |

These are actual policy inputs at the same probe pose. The [lighting review](../../docs/research/trials/dock-window-001/evidence.json) found clearer ruler marks across eight side views. Peak horizontal error in the red tip estimate grew from 0.535 to 0.575 pixels. The comparison uses simulated cameras only.

### Fixed focus on Reversing Rail

Use `--renderer cycles-lens` to keep the window light and trace rays through a nine-blade f/3.2 aperture. Both views keep their focus fixed throughout the episode, including the earlier side exposure. The rear panel seam softens while the gripper, ruler and swinging load remain near the focal plane.

| Window light, pinhole | Same pose, f/3.2 |
| --- | --- |
| ![Astra side exposure](../../docs/research/trials/rail-shuttle-fitted-astra-001/reversing-rail-0066/observation-7-1.png) | ![Optics replay of the same hand and carriage](../../docs/research/trials/rail-lens-rgb-001/f32-66-7-current-side.png) |

The [camera comparison](../../docs/research/trials/rail-lens-rgb-001/proof.json) covers 12 simulated views. All 472 ruler samples kept at least 20 levels of contrast on an 8-bit scale. Peak absolute tip localization error rose from 0.37 to 0.49 pixels. The [live RGB controller](../../docs/research/trials/rail-lens-rgb-001/) delivered both calibration loads using the new cameras. Real lens and material measurements are still missing.

### Machined guides

`--renderer cycles-machined` keeps the same f/3.2 optics and adds recessed socket heads and sleeves around the guide rods. It applies to every image sent to the Reversing Rail policy, including earlier side exposures.

| Original guides | Sleeves and recessed fasteners |
| --- | --- |
| ![Hurdle replay with plain blocks](../../docs/research/trials/rail-machined-rgb-001/original-128-7-current-top.png) | ![Same pose with guide sleeves](../../docs/research/trials/rail-machined-rgb-001/final-128-7-current-top.png) |

The [geometry review](../../docs/research/trials/rail-machined-rgb-001/proof.json) checked 95,736 kinematic positions and 2,716 bore rays. The smallest moving clearance was 0.053 mm. All 224 sampled ruler marks stayed readable. These visual details leave the ideal sliding constraints unchanged. Bearing preload, wear and real camera performance remain unmeasured.

## Pendulum Dock

Move the orange handle to the teal mark and withdraw the Panda without leaving the brass bar swinging. Both rigs have the same appearance and the same total mass. A dense insert concealed in the bar changes its natural period. A hard stop can leave the cart in exactly the right place while the bar swings past the mark.

| Same 12 mm probe on seed 0 | Same probe on seed 1 |
| --- | --- |
| ![Bar nearly vertical after the test motion](../../docs/research/trials/pendulum-cycles-001/pendulum-dock-0000/observation-3-1.png) | ![Red tip displaced to the right after the same motion](../../docs/research/trials/pendulum-cycles-001/pendulum-dock-0001/observation-3-1.png) |

These are actual Cycles policy observations. The agent sees the frontal scale, an oblique view of the grasp, joint feedback, a local Jacobian and finger loads. It receives no object coordinates or IK waypoints. It sends seven absolute joint angles in radians, jaw opening in mm and a duration of 100–5,000 ms. Each of the 16 allowed commands includes 50 ms of settling after the movement. Planning pauses physics.

The [Panda URDF](../../reasoning_bench/assets/panda/panda.urdf) drives both fingers through contact with the handle. The 260 g cart slides on a passive rail. The 90 g suspended bar rotates freely at its bearing. Touching the fixture outside the handle or striking a post ends the trial. After a command, keep the jaws at least 45 mm apart and the tip at least 165 mm above the table. The cart must stay below 5 mm/s and meet the following limits continuously for 250 ms, including the time spent checking the hold in the deadline.

| Level | Position tolerance | Angular tolerance | Angular speed limit | Timer from 0.5 mm travel | Timer from first contact above 0.1 N |
| --- | --- | --- | --- | --- | --- |
| 1 | ±6 mm | ±3° | 0.628 rad/s | 4.50 s | 4.65 s |
| 2 | ±4 mm | ±1.8° | 0.377 rad/s | 2.45 s | 2.60 s |
| 3 | ±2.5 mm | ±1° | 0.209 rad/s | 1.80 s | 1.95 s |

Seeds 0–31 start the timer at 0.5 mm of displacement from the start. Seeds 32 and above use the contact timer, with forces rounded to 0.1 N and impulses to 0.01 N s. Seeds 32–63 repeat the earlier layouts. The extra 150 ms allow for closing the fingers. Run the conditions separately. An episode pair scores only when both trials succeed.

Seeds **64–95** repeat the mechanisms, deadlines and instruments of 32–63 with the cameras physically displaced. Each mount moves by 1.57–3.77 mm in three dimensions. The two hidden loads in a pair share the same mounts. Lighting and focal lengths stay fixed. Both renderers use the displaced viewpoints. The agent can use the scale on the fixture to register its observations. The CLI scores the two camera conditions separately.

```bash
reasoning-bench run --task pendulum-dock --interface servo --camera-only --level 3 \
  --seeds 32 33 --model codex/gpt-6.3-astra --max-calls 16 --save-frames \
  --out runs/pendulum-astra --live

reasoning-bench run --task pendulum-dock --interface servo --camera-only --level 3 \
  --seeds 0 1 2 3 4 5 6 7 --policy examples/pendulum_adaptive.py:Policy \
  --out runs/pendulum
reasoning-bench replay runs/pendulum

reasoning-bench run --task pendulum-dock --interface servo --camera-only --level 3 \
  --seeds 64 65 --policy examples/pendulum_registered.py:Visual --save-frames \
  --out runs/remounted
```

The [registered controllers](../../examples/pendulum_registered.py) use the printed ruler to correct camera alignment. Choose `Policy` for the calibrated timing rule or `Visual` for a second visual measurement when braking the short-period load. Both use a fixture-specific mapping from the target distance to seven absolute Panda joint commands.

### Measuring swing from two exposures

Add `--motion-pair` for a side exposure taken 40 ms before each post-motion decision. At reset the agent receives the oblique and side views. After one or several commands it receives those same two current views followed by the earlier side view. The simulator retains the past pose during the command. No extra time passes while producing this observation. Python policies receive `rgb_side_earlier` and `side_history_ms` after the first command. Keep the scores for this condition separate.

```bash
reasoning-bench run --task pendulum-dock --interface servo --level 3 --camera-only \
  --motion-pair --seeds 32 33 --model codex/gpt-6.3-astra --max-calls 16 \
  --save-frames --out runs/pendulum-motion --live
```

For the [scripted motion controller](../../examples/pendulum_motion.py), replace `--model codex/gpt-6.3-astra` with `--policy examples/pendulum_motion.py:Policy` and choose a new output directory. It estimates the load from the change in marker position across 40 ms. Its calibration assumes this camera lens and the fixture's 1 mm spacing between possible insert depths.

Add `--renderer cycles` for path-traced images in the policy loop. The live viewer uses MuJoCo. The [fixed controller](../../examples/pendulum_dock.py) measures the red tip after the probe and selects one of two calibrated motions. The [adaptive controller](../../examples/pendulum_adaptive.py) uses the tip and pad forces to adjust braking duration and distance. Both depend on this fixture. [The experiments](../../docs/research/campaign.md#pendulum-dock) include failures, a timing shortcut, physical feasibility checks and camera limitations.

### Sensor sensitivity

Use `--camera-noise dim --noise-seed 157` on any Pendulum Dock agent or custom policy. The images delivered to the controller and written by `--save-frames` include the perturbation. MuJoCo dynamics and the spectator view are unchanged. The generator uses the noise seed, physical exposure tick and camera index. Identical reset scenes share identical images across both loads. Change the noise seed to repeat the run with fresh draws.

The `bright` and `dim` profiles approximate photon shot noise with 8,192 and 512 expected electrons at white. Both add 2 electrons RMS of read noise. `dim-blur` also applies a Gaussian blur with a standard deviation of 0.65 pixels. These synthetic settings operate on linearized display RGB. They have not been calibrated to a real camera.

### Concealed rotary damper

Seeds **96 and 97** share the same 85 mm target, insert position and total mass. A 6 g rotor inside the cart engages after 8.5° of free travel relative to the shaft. Its viscous resistance differs tenfold between trials. A gentle 12 mm probe leaves the rotor idle in both cases. The robot can learn about resistance during a larger motion and adjust its braking before it runs out of time.

```bash
reasoning-bench run --task pendulum-dock --interface servo --level 3 --camera-only \
  --seeds 96 97 --model codex/gpt-6.3-astra --save-frames --out runs/damper --live
```

The [calibrated example](../../examples/pendulum_damper.py) reads the distance between the blue cart and the red marker after the fourth command. Use `--policy examples/pendulum_damper.py:Policy` in place of the model flag to try it. This condition scores separately from the free pendulum.

Seeds **98 and 99** use the same physical pair. At level 3 the clock allows 1,720 ms from first contact, including the 250 ms hold. Levels 1 and 2 retain the ordinary contact deadlines. Use `--policy examples/pendulum_damper.py:Fast` for the shorter visual sequence.

**A fixed motion can solve both loads.** The `BlindGlide` example stays inside the free play on seeds 96–97. It runs out of time on 98–99. The `BlindCorrection` example moves back 7.5 mm while opening and lifting the jaws, and passes both shorter trials. These results show the value of precise motion control. Success alone cannot establish that an agent inferred the hidden resistance.

## Moving Catch

The orange handle and its brass foot hold back the blue carriage. Lifting the handle starts the clock. The robot must drop the same object into the moving cup, then get its fingers out of the way. A second damper on the far rail can slow the carriage after the pickup. At level 3 an upright foot has only 8 mm of clearance on each side.

| Lift the stop | Lead the cup | Let go | Clear the moving load |
| --- | --- | --- | --- |
| ![Raised brass stop and exposed return cables](gallery/moving-catch/100-5-side.png) | ![Foot positioned ahead of the carriage](gallery/moving-catch/100-7-side.png) | ![Brass foot resting on the dark liner](gallery/moving-catch/100-8-top.png) | ![Carriage crossing the finish with the gripper clear](gallery/moving-catch/100-final-top.png) |

These are Cycles camera frames from the reference trajectory on seed 100. Two tensioned cables pull the carriage through fixed guides. The white stripes mark its center. The timing window runs from the green marks to the red marks.

| Evaluation setup | Details |
| --- | --- |
| Embodiment | One [Franka Panda](../../reasoning_bench/assets/panda/panda.urdf) and parallel gripper |
| Inputs | Language, three RGB views, joint angles, tool pose, opening and finger forces. Use `--camera-only` to withhold numeric cup and handle positions. |
| Skills under test | Observing a change in motion, estimating time to interception, controlling release height and clearing the moving payload |
| Control | Up to 15 commands of seven joint angles, aperture and duration. Servo supplies a local Jacobian. Joints adds pickup and placement templates. Every command adds 300 ms of simulated hold time. Inference pauses the simulation. |
| Success | Release above the rim. The foot must enter the opening and land before X = 114 mm. Withdraw above 165 mm and maintain an upright, supported ride at 10 mm/s or faster for 250 ms. Both members of a pair must succeed. |

**Start with seeds 100 and 101**, the default pair. At the end of the reference hold the three cameras show the same scene in both episodes, but the measured speeds are 32.2 and 19.7 mm/s. Look back at the lift to tell them apart. Seeds 102 and 103 give the converse comparison with 100 and 101 respectively. The lift images match and the next images differ. For seeds 100–111 the model receives two images from its previous decision alongside the three current views. Custom policies manage their own image history.

Seeds 0–23 use an open track. Seeds 24–47 add a loading guard. On 48–63 the second brake changes the speed after the standard lift. Seeds 64–99 add intermediate drag values. Seed 100 introduces the cable mechanism, with 100–111 reserved for the [timed image comparisons](../../docs/research/campaign.md#when-two-speeds-look-identical). Higher seeds use randomized second-stage drag except for the chute groups below.

```bash
reasoning-bench run --task moving-catch --level 3 --seeds 100 101 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 15 \
  --camera-only --renderer cycles --save-frames --out runs/catch-servo --live

reasoning-bench run --task moving-catch --level 3 --seeds 100 101 \
  --interface joints --policy examples/catch_history.py:Policy \
  --rgb --camera-only --max-calls 15 --out runs/catch-rgb
reasoning-bench replay runs/catch-rgb
```

### Timed chute

**Try seeds 144 and 145 for a harder test.** The 32 mm foot must clear a fixed 36 mm square opening, with just 2 mm on either side. The level 3 cup below it allows 4 mm per side. The robot must predict when to open the fingers. Touching the lid ends the trial. A narrower exit slot lets the shaft travel with the cup after landing.

| First exposure | Second exposure | Alignment after shutter closes | Release after shutter closes |
| --- | --- | --- | --- |
| ![Raised stop and visible carriage](gallery/moving-catch/144-5-side.png) | ![Last view of the carrier before the drop](gallery/moving-catch/144-6-top.png) | ![Foot over the square aperture](gallery/moving-catch/144-7-side.png) | ![Shaft in the downstream slot](gallery/moving-catch/144-8-top.png) |

The first two images are inputs from the public Cycles camera policy on 144. The last two show the private feasibility run for reviewers. The live spectator can keep watching while the policy uses earlier frames.

- **128–131** allow on-demand views for 2.30 seconds after the foot clears 13 mm above the table or moves laterally by 3 mm. The first event starts the clock.
- **144–147** use the same dynamics and two exposures at 1.240 and 2.140 seconds after the trigger. Longer actions cannot shift these times. Before the trigger the cameras are live. Between exposures the last picture is repeated. Joint and finger sensors stay live throughout.
- Both groups require `--camera-only` for policies. Custom callbacks receive `camera_step` (the command during capture) and `camera_frozen` (a past image). After the trigger on 144–147, `exposure_clock` supplies elapsed and capture times in milliseconds. Model requests include the earlier side and front views. [Compare the two schedules](../../docs/research/campaign.md#the-timed-chute).

```bash
reasoning-bench run --task moving-catch --level 3 --seeds 144 145 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 15 \
  --camera-only --renderer cycles --save-frames --out runs/chute-servo --live

reasoning-bench run --task moving-catch --level 3 --seeds 144 145 146 147 \
  --interface joints --policy examples/catch_history.py:Chute \
  --camera-only --renderer cycles --save-frames --out runs/chute-rgb
```

### Variable opening

**Use seeds 160–163 to test whether a policy can adjust both aim and timing.** The opening moves between trials. Read its center from the two dark lines on the lid. The cup moves beneath it, and the camera takes just two exposures after lift, at 1.240 and 2.140 seconds. A good release needs both the location of the opening and an estimate of when the cup will get there.

| Before pickup on 160 | Same brake, different opening on 162 | First exposure after lift on 160 |
| --- | --- | --- |
| ![Two center marks beside the square port](gallery/moving-catch/160-top.png) | ![Square opening shifted to the left along the ruler](gallery/moving-catch/162-top.png) | ![Raised brass foot above the carriage beside the metal cover](gallery/moving-catch/160-5-side.png) |

These are unedited Cycles inputs to the [public camera controller](../../examples/port_catch.py) on 160. Across 160–223, each group of four trials crosses two openings with two brake settings. Compare 160 with 161 for the brake change and 160 with 162 for the opening change. The normal pair score counts both speeds at a single opening. [Camera and physics checks](../../docs/research/campaign.md#where-is-the-opening) report the two effects separately.

```bash
reasoning-bench run --task moving-catch --level 3 --seeds 160 161 162 163 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 15 \
  --camera-only --renderer cycles --save-frames --out runs/port-servo --live

reasoning-bench run --task moving-catch --level 3 --seeds 160 161 162 163 \
  --interface joints --policy examples/port_catch.py:Policy \
  --camera-only --renderer cycles --save-frames --out runs/port-rgb
```

For a **separate diagnostic**, add `--start-grasped` to a Moving Catch run with `--camera-only --interface servo` and use a fresh output directory. Three fixed joint commands close the gripper around the stop. The runner checks load on both fingers, verifies the carriage is stationary and leaves 12 of 15 commands to the policy. The agent still controls the lift, timing, release and withdrawal. Reports label these starts separately. Omit the flag for a full evaluation.

### Paired exposures

**Try 224–227 and 228–231 for visual memory.** With the standard pickup, two different brake settings put the cup at the same visible position in the last picture. Two others match in the first. Each single view is ambiguous, including the side and overhead cameras. The [controlled comparison](../../docs/research/campaign.md#when-either-photo-alone-is-ambiguous) checks the images byte for byte. An agent using direct joint commands can choose its own pickup, which may change the timing.

```bash
reasoning-bench run --task moving-catch --level 3 --seeds 224 225 226 227 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 15 \
  --camera-only --renderer cycles --save-frames --out runs/paired-servo --live
```

### Rail resistance

Seeds **240–247** add dry friction to the moving carriage and both damper shoes. They repeat the opening and viscous drag settings of 182, 183, 206, 207 and 160–163 in that order. The prompt specifies the added forces. This tests how a controller adapts its timing when a small persistent load slows the cup. The [rail measurements](../../docs/research/campaign.md#how-much-does-dry-resistance-change-a-catch) include a separate test of a slightly tilted table. Both disturbances are simulated assumptions.

```bash
reasoning-bench run --task moving-catch --level 3 --seeds 240 241 242 243 \
  --interface joints --policy examples/port_catch.py:Policy \
  --camera-only --renderer cycles --out runs/dry-ports --live
```

## Keyhole Track

The Panda must put a square brass foot through the only opening large enough to admit it. A narrower slot guides the stem. Under the roof, one obstacle rises from the floor and another hangs down. The arm has to lift the foot over one and duck under the other, in the right order. The goal is to set the foot down at the closed end and let go.

| Before pickup | After clearing the sill | After passing under the hanging gate |
| --- | --- | --- |
| ![Orange handle and brass key beside the slotted plate](../../docs/research/trials/key-joints-001/keyhole-track-0000/observation-0-1.png) | ![Brass foot high between the gates](../../docs/research/trials/key-joints-001/keyhole-track-0000/observation-10-2.png) | ![Brass foot low and clear of the second gate](../../docs/research/trials/key-joints-001/keyhole-track-0000/observation-12-2.png) |

These are actual Cycles inputs to Astra on seed 0. Changing the gate order changes which part of the path needs to be high.

| Evaluation setup | Details |
| --- | --- |
| Embodiment | One [Franka Panda](../../reasoning_bench/assets/panda/panda.urdf) with seven driven arm joints and a parallel gripper |
| Inputs | Language, overhead, oblique and low front RGB, arm and gripper state, fingertip contact history. Only the handle position is available as optional object telemetry. |
| Skills under test | Relating the overhead path to underside clearances, estimating depth, planning a path for the full object and controlling contact during insertion |
| Control | 25 commands, each with seven joint angles, aperture and duration. Servo mode supplies a local Jacobian. Joints mode also provides a pickup path and a grid of calibration poses. |
| Scoring | Pass both gates while the stem remains threaded. Place the foot on the floor within 2° of its original orientation, release and withdraw the tool tip to Z ≥ 165 mm. The final state must hold for 250 ms. Both episodes must pass. |

Level 1 allows one intermediate height throughout the cross passage. Levels 2 and 3 require a height change. The slot narrows from 24 to 21 to 18 mm around the 12 mm stem. Final position tolerances are 5, 3.5 and 2.4 mm per axis.

**Start with seeds 20 and 21**, the default pair. Both gates move along X between episodes. For an upright 32 mm foot on these trials, the window for changing height is only 6 mm wide. Seeds 0–7 instead use fixed gate positions. From seed 8, the evaluator stops a trial if the summed gate contact force exceeds 75 N or its accumulated normal impulse exceeds 0.5 N·s. The [experiment log](../../docs/research/campaign.md#keyhole-track) explains the shortcut this catches.

```bash
reasoning-bench run --task keyhole-track --level 3 --interface servo \
  --model codex/gpt-6.3-astra --renderer cycles --camera-only --save-frames \
  --max-calls 16 --live --out runs/key-servo
reasoning-bench run --task keyhole-track --level 3 --interface joints \
  --policy examples/keyhole_track.py:Policy --camera-only --rgb --out runs/key-rgb
reasoning-bench replay runs/key-rgb
```

### Quarter-turn key

**Use seeds 128–143 at level 3.** A rectangular foot hangs 5 mm off the stem. Its 36 mm side fits through the entrance, then faces a gap only 28 mm wide. Turning the wrist moves the offset from one axis to another. The arm needs to account for that shift as it changes height, then restore the key's starting orientation before releasing it.

| Inspect the offset | Identify the gates | Rotate at the bend |
| --- | --- | --- |
| ![Lifted brass key with the foot offset from the stem](gallery/keyhole-track/128-5-side.png) | ![A header on the left and a sill on the right](gallery/keyhole-track/128-5-detail.png) | ![Panda turning the orange handle inside the slot](gallery/keyhole-track/128-9-side.png) |

| Insert below the header | Center the narrow side in the gap | Lift above the sill |
| --- | --- | --- |
| ![The wide face enters the jig](gallery/keyhole-track/128-7-detail.png) | ![The turned brass foot fits between the gates](gallery/keyhole-track/128-10-detail.png) | ![The turned foot clears the floor obstacle](gallery/keyhole-track/128-11-detail.png) |

The first two images are the actual Cycles views read by the [public controller](../../examples/turn_key.py) on 128. The other four replay its motor commands. Comparing 128 with 129 changes gate order. Comparing 128 with 130 reverses the flange offset. The [camera and contact tests](../../docs/research/campaign.md#quarter-turn-key) separate these two decisions.

The direct servo command gives the agent joint and fingertip feedback, a local Jacobian and the camera views. The second command runs the calibrated baseline using the public joint grid.

```bash
reasoning-bench run --task keyhole-track --level 3 --seeds 128 129 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 25 \
  --camera-only --renderer cycles --save-frames --out runs/turn-servo --live

reasoning-bench run --task keyhole-track --level 3 --seeds 128 129 130 131 \
  --interface joints --policy examples/turn_key.py:Policy \
  --camera-only --renderer cycles --out runs/turn-rgb --live
```

### Enclosed key

**Use seeds 160–175 at level 3.** A single side camera shows the pickup and slot. The two gates inside the housing can be installed in either order. The robot needs to inspect the offset of the brass foot, insert it, then use a gentle probe to choose the height for the first turn. Pushing against a gate for too long ends the episode even when the peak load is modest.

| Before pickup | Inspect the offset | Probe the first gate |
| --- | --- | --- |
| ![Orange handle beside the enclosed jig](gallery/keyhole-track/160-0-side.png) | ![The offset brass foot below the fingers](gallery/keyhole-track/160-5-side.png) | ![The flange is hidden as the gripper feels for a gate](gallery/keyhole-track/160-9-side.png) |

These are Cycles frames from the calibrated lift and probe on 160. The housing has physical walls. The two internal gates are also excluded from both camera renderers to prevent reflected light from revealing the order. The collision solver retains both gates. The [sensor specification](../../docs/policies.md#keyhole-track-and-inertial-trim) explains the encoder and pad resolutions.

Use the first command for direct joint control. The second runs a [scripted comparison](../../examples/feel_key.py) with the public joint grid. Its 20 commands include retreat, rotation, release and withdrawal. Either member of a pair can defeat a fixed choice of route. See the [touch and image interventions](../../docs/research/campaign.md#enclosed-key).

```bash
reasoning-bench run --task keyhole-track --level 3 --seeds 160 161 \
  --interface servo --model codex/gpt-6.3-astra --max-calls 25 \
  --camera-only --renderer cycles --save-frames --out runs/feel-servo --live

reasoning-bench run --task keyhole-track --level 3 --seeds 160 161 162 163 \
  --interface joints --policy examples/feel_key.py:Policy \
  --camera-only --renderer cycles --out runs/feel-grid --live
```

To compare [brief tactile events](../../docs/research/campaign.md#missed-contacts-and-sensor-timing), use `--seeds 192 193` with either command. The physical setup matches 160 and 161. A 10 ms force window captures taps that disappear from the final 100 ms average while the hand settles. For the calibrated script that locates the foot relative to its shaft, use `--policy examples/feel_key.py:Calibrated`.

Use **`--seeds 224 225`** for the [linked Panda fingers](../../docs/research/campaign.md#panda-finger-linkage). Seeds 224–239 repeat 192–207 with compliant 1:1 finger coupling and firmer travel stops. The command still specifies the total aperture. The linkage reduces grasp drift under asymmetric contact. Report the seed range because this changes the physics. Earlier runs retain the original independent fingers.

## Inertial Trim

The Panda picks up a sealed carrier by its amber handle. A 130 g mass can slide 55 mm either way along an internal rail. Accelerating and braking shifts the load. The robot must control that shift, place the carrier level on two bearings, release it and withdraw. Identical carriers can react differently to the same motion.

| Initial overhead view | Approaching the bearings | After release |
| --- | --- | --- |
| ![Case and fixture before the first pickup](../../docs/research/trials/trim-joints-001/inertial-trim-0000/observation-0-0.png) | ![Reference lowering the carrier over both bearings](../../docs/research/trials/trim-checks/approach.png) | ![Alignment marks over the supports after withdrawal](../../docs/research/trials/trim-checks/seated.png) |

The first image is an Astra input on seed 0. The other two use the front policy camera on the seed 24 reference trajectory. This close-up frames the bearings. The overhead and side views cover the neutral transport paths. Wide joint sweeps can leave the overhead frame.

| Evaluation setup | Details |
| --- | --- |
| Embodiment | One [Franka Panda](../../reasoning_bench/assets/panda/panda.urdf), seven arm joints and a parallel gripper |
| Inputs | Language, RGB, joint and tool state, simulated fingertip forces and signed moment about world Y. The policy never receives the internal position, friction or damping. |
| Control | 20 numeric joint commands. Servo mode supplies the local Jacobian. Joints mode also provides neutral IK waypoints. The policy chooses the timing. |
| Target | Right bearing supports 34%, 38%, 42%, 58%, 62% or 66% of total weight. Levels 1, 2 and 3 allow errors of 4, 2.5 and 1.5 percentage points. |
| Completion | Center within 1 mm on each axis, orientation within 1.5°, stable load after release and tool withdrawal to at least 165 mm. Both trials of a pair must succeed. |
| Skills under test | Inferring motion from the previous load reading, controlling momentum, and preserving the distribution while transporting and seating the case. See the [physical checks and model trials](../../docs/research/campaign.md#inertial-trim). |

**Use seeds 24 and above for level transport.** The default pair is 24 and 25. Tilting beyond 1.5° at any physics step ends the episode. Earlier calibration seeds 0–23 permit wrist tilting while moving. All seeds stop at rail speeds above 0.8 m/s or simulated stop compression above 1.3 mm.

Seeds 48–71 repeat the physical conditions of 24–47 with a 62° overhead view. Compare the same seed plus 24 to study framing. Count the two camera conditions separately. Later seeds retain the wide view and vary the rig again.

Run direct control with the signed-in CLI and Blender on PATH, or run the [calibrated feedback policy](../../examples/inertial_trim.py) locally.

```bash
reasoning-bench run --task inertial-trim --level 3 --seeds 24 25 --interface servo \
  --model codex/gpt-6.3-astra --renderer cycles --camera-only --save-frames \
  --max-calls 14 --live --out runs/trim-servo
reasoning-bench run --task inertial-trim --level 3 --seeds 24 25 --interface joints \
  --policy examples/inertial_trim.py:Policy --out runs/trim-control
reasoning-bench replay runs/trim-control
```

## Offset Socket

The Panda must seat a carrier on a receiving fixture. A pin under the carrier sits inside a wide recess at reset. Its position changes between paired trials. Lifting reveals the pin and lets the agent measure the offset between the grip and the pin before choosing where to lower the hand.

| Before pickup | Low inspection, right camera | High inspection, front camera |
| --- | --- | --- |
| ![Blue plate covering the recess and empty receiving socket](../../docs/research/trials/socket-slot-001/offset-socket-0024/observation-0-0.png) | ![Vertical pin seen through the lower aperture](../../docs/research/trials/socket-slot-001/offset-socket-0024/observation-5-1.png) | ![Same pin seen from the front through the upper aperture](../../docs/research/trials/socket-slot-001/offset-socket-0024/observation-6-2.png) |

These are the actual Cycles views sent to Astra on seed 24. The 14 mm square pin extends 24 mm below the plate. Ticks are 5 mm apart. The pin and the printed scale sit at different depths, so a direct reading can miss the opening. The calibrated right image measures Y and the front image measures X. The robot also receives language, joint and gripper feedback and simulated finger loads. Use `--camera-only` to withhold numeric plate coordinates.

| Level | Pin positions | Clearance per side |
| --- | --- | --- |
| 1 | Opposite sides along Y | 6 mm |
| 2 | Same side, different distances along Y | 3.5 mm |
| 3 | Both axes vary. Some pairs hold one axis constant. | 2.5 mm |

At level 3, start with seeds 0 and 1 for a single inspection height. From seed 24, solid screens separate the right and front views. Inspect over the cradle at tool heights of 135 and 195 mm. From seed 48, narrower slots close a sightline between these heights. The model receives the three current views and, on screened rigs, the previous decision's two inspection views. A Python policy can retain earlier observations itself.

The plate must rest fully on the fixture, with the entire pin inside the opening, its depth within 0.5 mm and the original orientation within 1.5°. Contact forces from the fixture on the plate must support its weight within 2%. Withdraw to 165 mm and hold for 250 ms. Both members of each pair must succeed within 20 commands each.

```bash
reasoning-bench run --task offset-socket --level 3 --seeds 48 49 --interface servo \
  --model codex/gpt-6.3-astra --camera-only --renderer cycles --save-frames \
  --max-calls 14 --live --out runs/socket-servo
reasoning-bench run --task offset-socket --level 3 --seeds 32 33 40 41 --interface joints \
  --policy examples/offset_socket.py:Policy --camera-only --rgb --save-frames --out runs/socket-rgb
reasoning-bench replay runs/socket-rgb
python -m tools.check_socket_views runs/socket-rgb --out runs/socket-swap.json
```

In `servo` mode the model writes each joint vector using local feedback and a Jacobian. In `joints` mode the [public RGB controller](../../examples/offset_socket.py) estimates two viewing rays and interpolates a grid of calibration poses. The privileged reference uses the hidden offset. See the [experiment log](../../docs/research/campaign.md#offset-socket) for contact measurements and limitations.

## Load Share

The Panda must place a movable pier so that it carries a requested fraction of a sealed beam's weight. The rest must sit on a fixed pedestal. Even when two beams look identical and twist the hand equally, they can require different support positions. The policy has language, RGB, joint feedback and simulated fingertip forces and moments.

| Overhead at reset, seed 0 | Weighing the beam, seed 4 |
| --- | --- |
| ![The ruler and both narrow steel bearings in the policy image](../../docs/research/trials/share-servo-001/load-share-0000/observation-0-0.png) | ![The Panda holding the deck clear of the bench by its amber grip](../../docs/research/trials/share-joints-001/load-share-0004/observation-5-1.png) |

1. Suspend the beam by both fingertips for 100 ms before moving the pier more than 2 mm. The starting beam center is 9 mm above the bench and must rise to at least 20 mm. Read the load while the hand is still.
2. Set the beam back down. Place the pier anywhere 55–90 mm either side of the pedestal, within 3 mm of its Y coordinate. Ruler ticks are 5 mm apart.
3. Lay the beam across the supports, release and withdraw to 165 mm. Both contacts must account for the beam's weight within 1%. MuJoCo measures the vertical reaction from the pier on the beam. The assembly must hold for 250 ms. The budget is 30 commands. Only complete pairs earn credit.

| Level | Beam center tolerance per axis | Load error allowed | Alignment of both parts |
| --- | --- | --- | --- |
| 1 | 1.5 mm | 2 percentage points | 1.5° |
| 2 | 1.3 mm | 1.5 percentage points | 1.5° |
| 3, seeds 0–3 | 1.2 mm | 1.2 percentage points | 1.5° |
| 3, seeds 4 onward | 0.7 mm | 0.8 percentage points | 1° |

At level 3, seeds 4–7 cross total weight and center of mass. Seeds 8–11 repeat those beams with a new target. Seeds 12–19 mirror the internal weights. Each subsequent block of 16 varies the goals, rig and ballast. Transfer cases use 0.8 mm bearing strips and simulated downward force and pitch moment resolutions of 0.02 N and 0.0002 N·m. Earlier cases use 2 mm strips and the [Ballast Bridge](#ballast-bridge) sensor settings. Hardware calibration is pending.

The [public estimator](../../examples/load_share.py) divides the signed pitch moment by the product of total downward force and target fraction. This gives a signed distance in meters under a point-contact assumption. It blends the two public joint paths calibrated at ±73 mm. Substitute `FixedSpan` or `WeightThreshold` for `Policy` to test simpler rules. The privileged reference uses the hidden masses. In `servo` mode the model receives a local Jacobian and writes every joint command without candidate paths. With `--camera-only`, the prompt still specifies the rig and goal, and the robot keeps its own sensors. Live object coordinates are withheld.

```bash
reasoning-bench run --task load-share --level 3 --seeds 4 5 6 7 8 9 10 11 \
  --interface joints --policy examples/load_share.py:Policy --out runs/share-estimator
reasoning-bench run --task load-share --level 3 --seeds 4 5 --interface servo \
  --model codex/gpt-6.3-astra --renderer cycles --camera-only --save-frames \
  --max-calls 14 --live --out runs/share-servo
reasoning-bench report runs/share-servo
reasoning-bench replay runs/share-servo
```

Cycles requires local Blender. Omit `--renderer cycles` for MuJoCo cameras. See the [experiment log](../../docs/research/campaign.md#load-share) for fixed-command replays, controls and simulation limits.

## Ballast Bridge

The Panda must balance a sealed beam on a fixed pedestal and **one movable pier**. The beam looks identical across a pair, but moving its internal weight changes where the pier has to go. The initial camera images and motor options match. The model receives language, RGB, joint feedback and two simulated fingertip sensors. Use `--camera-only` to remove object coordinates while keeping the robot's own sensors.

| Before contact | Weighing the beam |
| --- | --- |
| ![Beam with amber handle, fixed pedestal and two possible pier positions](../../docs/research/trials/bridge-joints-003/ballast-bridge-0008/observation-0-0.png) | ![Actual oblique policy camera showing the Panda holding the beam clear of the bench](../../docs/research/trials/bridge-joints-003/ballast-bridge-0008/observation-5-1.png) |

Lift the deck center to at least 20 mm for 100 ms before moving the pier more than 2 mm on any axis. Only the two pads may carry the beam during that interval. A contact counts above 0.05 N. Place the pier on one of the marked sites, set the beam down level and withdraw to 165 mm. Both supports must each carry at least 10% of the beam's weight and together account for it to within 2%. The result must hold for 250 ms. The budget is 30 commands. Only complete pairs earn credit.

Levels 1, 2 and 3 allow placement errors below 7, 5 and 3 mm per axis. The first pairs use a central pedestal. At level 3 from seed 8 onward, each group of four seeds shares one **off-center** pedestal. On seeds 8 and 9 the beam twists the hand in the same direction with nearly the same torque, but each requires a different support position. Read the [experiment log](../../docs/research/campaign.md#ballast-bridge) for the numerical checks.

Both interfaces report `pad_history`. Its `moment_y_nm` field measures the total signed contact moment on the hand about the pad midpoint along world Y. The averaging window is the last 100 ms. The policy sees forces in 0.1 N steps, moments in 0.001 N·m steps, normal impulses in 0.1 N·s steps and jaw aperture in 0.1 mm steps. The servo arm's aggregate contact force uses 0.5 N steps. These resolutions suppress simulator fingerprints. They are engineering choices pending sensor calibration. Replay records keep finer values.

Run the [public load estimator](../../examples/ballast_bridge.py) locally or compare Astra under the two control interfaces. The estimator and `joints` receive candidate joint paths. The `servo` model generates each nine-number vector from its own observations. Remove `--renderer cycles` to use MuJoCo RGB without Blender.

```bash
reasoning-bench run --task ballast-bridge --level 3 --seeds 8 9 10 11 \
  --interface joints --policy examples/ballast_bridge.py:Policy --out runs/bridge-load
reasoning-bench run --task ballast-bridge --level 3 --seeds 8 9 --interface joints \
  --model codex/gpt-6.3-astra --renderer cycles --max-calls 8 --live --out runs/bridge-joints
reasoning-bench run --task ballast-bridge --level 3 --seeds 8 9 --interface servo \
  --model codex/gpt-6.3-astra --renderer cycles --max-calls 8 --live --out runs/bridge-servo
reasoning-bench replay runs/bridge-servo
```

## Blind Brake

This additional experiment sits outside the original 20 tasks. The Panda strikes an amber puck on the rear lane. A collision sends the covered blue puck sliding. The robot must infer how much speed to use in the front lane, where the blue puck carries a different hidden load. The numerical reference uses a private calibration. The public waypoints give the same deliberately slow launch on both trials.

The two starting observations match across seeds `2k` and `2k+1`. A pair earns credit only if **both** variants pass. An incomplete pair earns zero. The rear collision must leave the blue puck stationary past the calibration mark before the front collision. Direct contact between the arm and either blue puck invalidates the outcome. Both strikers must stay behind their red lines at rest. The tool must withdraw and the result must hold for 250 ms. Level 3 allows a radial error below 4.5 mm.

At level 3, seeds 0–7 are calibration pairs. Seeds 8–11 share a 47 mm target and seeds 12–15 share a 70 mm target. Within each group, two frictions cross with two ballast assignments. The clear cover extends over the entire receiver at reset. Higher seeds cycle through the same eight transfer conditions except for 128–143. Count each condition once when comparing generalization.

**Seeds 128–143** repeat conditions 0–15 on pucks with three rounded sliding feet. These keep the cylindrical base clear of the table during ordinary motion. The change addresses a [spurious contact found in a stress test](../../docs/research/campaign.md#three-point-support-for-blind-brake). Report the two geometries separately.

```bash
reasoning-bench run --task blind-brake --level 3 --seeds 0 1 --policy reference --out runs/control
reasoning-bench run --task blind-brake --level 3 --seeds 0 1 --model codex/gpt-6.3-astra \
  --interface joints --camera-only --renderer cycles --save-frames --out runs/brake
reasoning-bench replay runs/brake
```

The `joints` interface gives candidate poses. Use `--interface servo` for direct control without suggestions. Both require nine numbers per command. The `--camera-only` option on Lab tasks removes numerical object readings from the current input, action history and retry feedback. It preserves the language goal, joint feedback, tool pose and the chosen interface. The full evaluator log still records physical measurements for replay.

With Blender on PATH, `--renderer cycles` renders the current MuJoCo pose at every decision. The model receives overhead and oblique RGB views. A local policy receives the overhead view. Rendering pauses simulation time. The live spectator and video replay still use MuJoCo. The optional renderer fails explicitly if unavailable. The [campaign log](../../docs/research/campaign.md) gives measured results, shortcuts and limitations.

## Covered Spring Latch

The Panda has 12 commands to press the rubber cap, slide a carriage 40 mm away from the robot and withdraw. Two steel ears have to enter a concealed channel. Pressing too hard can leave them below the opening. The first 9 mm of travel feel the same across the three channel heights. A short forward push tests whether the ears have cleared the lip.

![Initial policy view of the covered latch](../../docs/research/trials/keeper-astra-001/spring-latch-0128/observation-0-0.png)

The task tests active touch, memory of previous contacts and controlled release. With `--camera-only --interface servo`, the policy gets RGB, arm feedback, the local Jacobian and finger loads. It sends seven joint targets in radians, jaw opening in mm and duration in ms. The channel height and IK targets stay private. The carriage must remain seated after the fingers withdraw.

```bash
reasoning-bench run --task spring-latch --level 1 --seeds 128 129 130 \
  --camera-only --interface servo --model codex/gpt-6.3-astra \
  --max-calls 12 --save-frames --out runs/keeper-astra --live

reasoning-bench run --task spring-latch --level 1 --seeds 128 129 130 131 132 133 \
  --camera-only --interface servo --rgb --policy examples/keeper.py:Policy \
  --out runs/keeper-probe
python -m tools.check_keeper_trials runs/keeper-probe --out runs/transfer.json
```

Level 1 reserves 128–130 for the initial triplet and 131–133 for reordered channels shifted by 1 mm. The [calibrated example](../../examples/keeper.py) decides when to slide using changes in fingertip load. The [contact experiments](../../docs/research/campaign.md#covered-spring-latch) include fixed-depth controls, force perturbations and a timestep-sensitive overload.

Use seeds `144 145 146 147 148 149` for the same six channels with a firmer travel limit and a nearly critically damped plunger. The original cases remain available to reproduce older contact traces. Earlier random level 1 trials on these twelve reserved seeds need their original code revision.

### Looking under the wrist

The optional workshop camera sends the policy a 640 × 640 path-traced image from the front of the bench. On the overhead camera the wrist often hides the entire cap. The lower view keeps its orange edge visible while the fingers press. The rear target can still disappear behind the hand.

| Before contact | Press | Slide |
| --- | --- | --- |
| ![Covered plunger](../../docs/research/trials/keeper-camera/workshop-128-reset.png) | ![Fingers holding the plunger down](../../docs/research/trials/keeper-camera/workshop-128-pressed.png) | ![Fingers and plunger after the slide](../../docs/research/trials/keeper-camera/workshop-128-slide.png) |

Use local Blender on your PATH for `--renderer workshop`. Every decision pauses simulation while the camera renders. These example views use the calibrated controller. The live agent chooses its own joint angles.

```bash
reasoning-bench run --task spring-latch --level 1 --seeds 144 145 146 \
  --camera-only --interface servo --renderer workshop --pad-monitor report \
  --model codex/gpt-6.3-astra --max-calls 12 --save-frames \
  --out runs/keeper-workshop --live
reasoning-bench replay runs/keeper-workshop
python -m tools.check_keeper_trials runs/keeper-workshop --frames --out runs/workshop-check.json
```

Changing the camera and selecting a motion limit are independent choices. Keep `--renderer mujoco` for the faster overhead view. Omit `--pad-monitor` for the original servo interface.

| Pad monitor | What changes |
| --- | --- |
| `report` | Adds fixture dimensions, current pad bounds, measured tip displacement, peak hand load and resistance along Y. The requested trajectory runs under the original limits. |
| `guard` | Adds the same measurements and interrupts a descent below 60 mm or an approach to a side cover. The servos hold the measured angles, the physics continues through settling and the policy gets another observation if it has budget left. |

Both settings expose only robot measurements and static dimensions. Channel depth and plunger position stay hidden. The guard checks sampled pad positions and can miss high forces inside the slot. Report these scores separately. See the [transfer tests](../../docs/research/campaign.md#does-astra-use-fingertip-feedback).

### Two covered channels

The Panda has 20 direct joint commands. Slide a spring-loaded cap through two independent openings. The steel ears clear the first opening at 31 mm of travel and enter the next one at 36 mm. Adjust the depth in that 5 mm gap. The cap must stay within 4 mm of the 40 mm target while both ears support spring load and the hand stays clear for 250 ms.

| Level 1 seeds | Fixture | Variation |
| --- | --- | --- |
| 160–167 | Flat cap | Two hidden depths per channel, all four combinations and a shifted repeat |
| 168–175 | Fixed front bar | Same combinations with less room to regrip |
| 176–183 | Raised edges on the moving cap | Same combinations with a 28 mm clear span |

Run complete groups of four on these fixtures. The CLI reports both the episode score and the number of fully solved groups. A subset leaves missing episodes in that count. The policy sees its joints, local Jacobian and sensor history. No IK action library, seed or channel heights are provided. The [examples](../../examples/double_keeper.py) include a calibrated force controller and blind regrips that exploit the mechanics. See the [failure analysis](../../docs/research/campaign.md#two-stage-spring-latch) before interpreting success as reasoning.

```bash
reasoning-bench run --task spring-latch --level 1 --seeds 160 161 162 163 \
  --camera-only --interface servo --pad-monitor guard --renderer stereo \
  --model codex/gpt-6.3-astra --save-frames --out runs/double-stereo --live
reasoning-bench replay runs/double-stereo
python -m tools.check_keeper_trials runs/double-stereo --frames --out runs/double-check.json
```

With local Blender, `--renderer stereo` sends two simultaneous Cycles images in this order. Custom policies receive `rgb` and `rgb_side`. In the [replayed approach](../../docs/research/trials/keeper-camera/trial-145.json) below, the lowest pad is still 14 mm above the rubber. The second image makes that gap visible. Use `--renderer mujoco` for one overhead image.

| Oblique | Front elevation |
| --- | --- |
| ![Apparent contact in the oblique image](../../docs/research/trials/keeper-camera/trial-145-1-top.png) | ![Clearance visible under the fingers](../../docs/research/trials/keeper-camera/trial-145-1-side.png) |

#### Fixed focus and a neutral background

Select `--renderer benchpair` in the same command for the two 640 × 640 policy images below. The lenses keep the same centers and fields of view as `stereo`. Their focus stays fixed as the hand moves. The backdrop is a rendering prop behind the latch. Only the mechanism and arm participate in contact. The two examples show the same pre-contact pose replayed from Astra on seed 160.

| Oblique at f/11 | Front at f/16 |
| --- | --- |
| ![Fingertip alignment viewed from above](../../docs/research/trials/keeper-camera/benchpair/benchpair-160-1-top.png) | ![Clear gap against the neutral background](../../docs/research/trials/keeper-camera/benchpair/benchpair-160-1-side.png) |

See the [same-pose comparison](../../docs/research/campaign.md#two-views-of-the-same-press) for the change in visibility and its limitations.

### Precision latch

Seeds 192–200 narrow the openings to 14 mm. Each channel has three possible depths. A blocked push at the middle height can feel the same whether the opening is higher or lower. The policy can learn more by probing again. Seeds 201–209 repeat the nine combinations in a different order with each depth shifted by 0.5 mm. Run the two matrices separately from the wider channels.

```bash
reasoning-bench run --task spring-latch --level 1 --seeds 192 193 194 195 196 197 198 199 200 \
  --camera-only --interface servo --pad-monitor guard --renderer mujoco \
  --model codex/gpt-6.3-astra --save-frames --out runs/precision --live
reasoning-bench replay runs/precision
reasoning-bench report runs/precision --json
```

For comparison, replace `--model codex/gpt-6.3-astra` with `--policy examples/precision_keeper.py:Policy` or `--policy examples/precision_sweep.py:BlindSweep` and choose a new output directory. Both controllers can solve every tested layout. Their [peak loads differ](../../docs/research/campaign.md#precision-latch). The report counts successful releases at or below several peak hand loads in newtons. The thresholds are retrospective diagnostics. They do not change the simulation or score. The JSON field `success_peaks_n` lists the recorded peaks in ascending order.

The [slower fixed sweep](../../examples/gentle_sweep.py) also solves every layout under 15 N. Use `report` to check a combination of limits on the same successful episodes. For example, the following command counts releases within 20 simulated seconds, 15 N peak load and 80 N·s accumulated normal impulse.

```bash
reasoning-bench report runs/precision --max-sim-s 20 --max-hand-n 15 --max-impulse-ns 80
```

All three flags are optional for Lab reports. Simulated time includes settling and the release hold. Waiting for the model or renderer adds no simulated time. Impulse integrates the sum of normal forces on the hand, so a long press at moderate force can accumulate a large impulse. The [comparison](../../docs/research/campaign.md#can-a-blind-controller-also-press-gently) uses these limits to illustrate a tradeoff. The official score and the saved episode remain unchanged.

### Gauge comparator

A single press can reveal a hidden stop. Which of two stops matches its partner? On seeds 224–229 the Panda must compare the downward travel of a spring plunger at two positions, then slide it through a narrow opening to sort the pair. Seeds 230–235 shift the travel limits and reverse the pairing. Each stop appears with both answers. Try the second set by changing the seed list and output directory.

```bash
reasoning-bench run --task spring-latch --level 1 --seeds 224 225 226 227 228 229 \
  --interface servo --camera-only --pad-monitor guard --model codex/gpt-6.3-astra \
  --max-calls 20 --save-frames --out runs/compare --live
reasoning-bench replay runs/compare
python -m tools.check_keeper_trials runs/compare --frames --out runs/compare-transfer.json
```

The robot gets RGB, joint measurements, a local Jacobian and fingertip readings. To run the calibrated [two-probe controller](../../examples/comparator.py), replace the model argument with `--policy examples/comparator.py:Policy`, remove `--save-frames` and choose a new output directory. For the [blind sweep](../../examples/comparator_sweep.py) use `--policy examples/comparator_sweep.py:BlindSweep`. Run each set separately from other latch variants.

- At Y = −10 and +10 mm, the underside of each steel ear can touch a concealed stop. A difference of at most 1 mm calls for the rear bin (+Y). A difference of at least 3 mm calls for the front bin (−Y).
- At 16 mm of travel the ears enter a narrow passage. Maintain 10–13 mm depression until the ears clear the lip. Entering the wrong bin by 30 mm ends the episode at that simulation step.
- Release at 42 ± 3 mm. Both roofs must carry load for 250 ms with the hand clear. Reports include individual success, fully solved sets of six and missing episodes.

With `--pad-monitor force`, low approaches can take longer and 4 ms of combined normal pad load at 14 N or above can interrupt a command. The controller gets a new observation after settling. This changes the actuator protocol. Keep these results separate from `guard` runs. See the [experiment and blind controls](../../docs/research/campaign.md#gauge-comparator) for limitations.

## Tasks

Each picture is a Cycles render of a pose from a successful MuJoCo rollout. The live cameras use the MuJoCo renderer. The linked records contain the seed, exact goal, measurements, motor commands and final state. A successful demonstration shows feasibility on that case.

### Assembly

| Recorded pose | Task | Reasoning and success condition |
| --- | --- | --- |
| [![Span Bridge](gallery/span-bridge.png)](gallery/span-bridge.png) | <a name="span-bridge"></a>**05 · Span Bridge**<br>`span-bridge`<br>[Replay data](../../docs/baselines/lab/development/span-bridge/episode.json) | **Load paths and matching support heights**<br>Choose two equally tall piers. Both must carry the brass deck after release. |
| [![Friction Lift](gallery/friction-lift.png)](gallery/friction-lift.png) | <a name="friction-lift"></a>**06 · Friction Lift**<br>`friction-lift`<br>[Replay data](../../docs/baselines/lab/development/friction-lift/episode.json) | **Active mass identification under bounded grip**<br>Use a weak grasp to locate the light case. Deliver it and leave the others at home. |
| [![Cantilever](gallery/cantilever.png)](gallery/cantilever.png) | <a name="cantilever"></a>**07 · Cantilever**<br>`cantilever`<br>[Replay data](../../docs/baselines/lab/development/cantilever/episode.json) | **Stack stability and nested centres of mass**<br>Project the top bar beyond the pedestal while every layer still supports the load above it. |
| [![Twin Pin](gallery/twin-pin.png)](gallery/twin-pin.png) | <a name="twin-pin"></a>**08 · Twin Pin**<br>`twin-pin`<br>[Replay data](../../docs/baselines/lab/development/twin-pin/episode.json) | **Relative spacing and insertion clearance**<br>Match the spacing of two teeth to the socket, then insert the plug to full depth. |
| [![Pallet Cycle](gallery/pallet-cycle.png)](gallery/pallet-cycle.png) | <a name="pallet-cycle"></a>**09 · Pallet Cycle**<br>`pallet-cycle`<br>[Replay data](../../docs/baselines/lab/development/pallet-cycle/episode.json) | **Permutation planning with one empty bay**<br>Reorder the front row using one empty rear bay. An occupied bay can jam the grasp. |

### Mechanisms

| Recorded pose | Task | Reasoning and success condition |
| --- | --- | --- |
| [![Crossbolt](gallery/crossbolt.png)](gallery/crossbolt.png) | <a name="crossbolt"></a>**10 · Crossbolt**<br>`crossbolt`<br>[Replay data](../../docs/baselines/lab/development/crossbolt/episode.json) | **Mechanical interlocks and reversible sequences**<br>Clear the carriage path. Restore the bolts on levels 2 and 3. |
| [![Abacus](gallery/abacus.png)](gallery/abacus.png) | <a name="abacus"></a>**11 · Abacus**<br>`abacus`<br>[Replay data](../../docs/baselines/lab/development/abacus/episode.json) | **Unilateral contact, grouping and spatial arithmetic**<br>Align selected counters with brass dots while preserving the other counters. |
| [![Index Wheel](gallery/index-wheel.png)](gallery/index-wheel.png) | <a name="index-wheel"></a>**12 · Index Wheel**<br>`index-wheel`<br>[Replay data](../../docs/baselines/lab/development/index-wheel/episode.json) | **Rotary indexing and tangential contact**<br>Turn an offset crank through a sequence of arcs until the pointer reaches the target. |
| [![Rocker Bank](gallery/rocker-bank.png)](gallery/rocker-bank.png) | <a name="rocker-bank"></a>**13 · Rocker Bank**<br>`rocker-bank`<br>[Replay data](../../docs/baselines/lab/development/rocker-bank/episode.json) | **Lever inversion and relative orientation**<br>Press the correct end of each lever so the specified side finishes higher. |
| [![Spring Latch](gallery/spring-latch.png)](gallery/spring-latch.png) | <a name="spring-latch"></a>**14 · Spring Latch**<br>`spring-latch`<br>[Replay data](../../docs/baselines/lab/development/spring-latch/episode.json) | **Compression, shear and mechanical capture**<br>Compress each plunger and slide the steel ear under its keeper before release. |

### Sliding and impacts

| Recorded pose | Task | Reasoning and success condition |
| --- | --- | --- |
| [![Shuffleboard](gallery/shuffleboard.png)](gallery/shuffleboard.png) | <a name="shuffleboard"></a>**15 · Shuffleboard**<br>`shuffleboard`<br>[Replay data](../../docs/baselines/lab/development/shuffleboard/episode.json) | **Infer sliding friction and time a release**<br>Time a push to stop at the target. On levels 2 and 3, probe friction with a spare slider. |
| [![Impact Relay](gallery/relay-impact.png)](gallery/relay-impact.png) | <a name="relay-impact"></a>**16 · Impact Relay**<br>`relay-impact`<br>[Replay data](../../docs/baselines/lab/development/relay-impact/episode.json) | **Transfer momentum under a protective cover**<br>Strike the first puck to move the second under a cover without crossing the foul line. |
| [![Offset Gates](gallery/elbow-route.png)](gallery/elbow-route.png) | <a name="elbow-route"></a>**17 · Offset Gates**<br>`elbow-route`<br>[Replay data](../../docs/baselines/lab/development/elbow-route/episode.json) | **Route a slider through staggered openings**<br>Thread a tile through offset openings using separate contact strokes. |
| [![Sliding Rack](gallery/rack-sort.png)](gallery/rack-sort.png) | <a name="rack-sort"></a>**18 · Sliding Rack**<br>`rack-sort`<br>[Replay data](../../docs/baselines/lab/development/rack-sort/episode.json) | **Plan a spatial permutation using one vacant station**<br>Permute five tiles by pushing into the vacancy. A push can change access to other tiles. |
| [![Slot Turn](gallery/slot-turn.png)](gallery/slot-turn.png) | <a name="slot-turn"></a>**19 · Slot Turn**<br>`slot-turn`<br>[Replay data](../../docs/baselines/lab/development/slot-turn/episode.json) | **Use a fence to rotate and feed a skewed billet**<br>Turn a skewed billet against a fence before feeding it into a narrow slot. |
| [![Domino Fork](gallery/domino-fork.png)](gallery/domino-fork.png) | <a name="domino-fork"></a>**20 · Domino Fork**<br>`domino-fork`<br>[Replay data](../../docs/baselines/lab/development/domino-fork/episode.json) | **Predict separate cascades and preserve fragile branches**<br>Tip only the chosen branches. Preserve the neighboring dominoes. |

### Domino Fork contact and camera options

The standard scene keeps the original trajectories and contact parameters. The experimental `--domino-profile impact-v1` separates hand contacts from tile impacts, couples the finger slides and uses a 0.5 ms physics step. The scripted sweep travels 31 mm at a height of 27 mm. A servo agent chooses its own motion. Keep profile and camera results separate. In particular, some [recorded overloads change at finer time steps](../../docs/research/trials/domino-001/).

Run the scripted control, then try the same board with the signed-in Astra CLI.

```bash
reasoning-bench run --task domino-fork --level 3 --seeds 2 \
  --domino-profile impact-v1 --palm-profile segmented-v1 \
  --interface joints --policy reference --out runs/domino-reference
reasoning-bench replay runs/domino-reference

reasoning-bench run --task domino-fork --level 3 --seeds 2 \
  --domino-profile impact-v1 --palm-profile segmented-v1 \
  --model codex/gpt-6.3-astra --interface servo --named-joints --rated-joints \
  --camera-only --camera inspection --max-calls 12 --save-frames \
  --live --out runs/domino-agent
reasoning-bench replay runs/domino-agent
```

With `--camera inspection`, the policy gets simultaneous overhead, side and front views. A custom policy receives them as `rgb`, `rgb_side` and `rgb_detail`. Without that option, a model gets the usual overhead and side images, and a custom RGB policy gets the overhead image. Add `--renderer cycles` for ray-traced inputs with local Blender. The [camera comparison](../../docs/research/trials/domino-001/optics.md) shows where the wrist blocks the view.

## Robot interface

Every model receives the language goal, public measurements such as object centres or fixture positions, measured joints, tool position and gripper opening. The default model input adds overhead and side RGB images. Inspection rounds add an oblique view. Use `--images never` for a state-only model run. These experiments include simulator measurements, so report them separately from any vision-only benchmark.

| Interface | What the agent chooses | Assistance |
| --- | --- | --- |
| `hybrid` | Named strokes or numeric commands | Inverse kinematics converts strokes into joint targets. |
| `joints` | Numeric commands only | The model sees unranked candidate joint trajectories for all strokes. It must choose and send each vector. |
| `servo` | Numeric commands only | The model gets a local geometric Jacobian, joint limits, hand rotation, contact force and per-command fingertip readings. No candidate trajectories are provided. IK sets the initial pose. |

Each numeric command is `[q1, q2, q3, q4, q5, q6, q7, opening_mm, duration_ms]`. Use absolute radians, a jaw opening from 0 to 79 mm and 100 to 5000 ms per command. The first three Jacobian rows give world displacement in mm per radian. The last three give world angular displacement in radians per radian. The initial jaws close along X.

In servo mode `pad_history` contains one reading per completed command, even when the actor batches several commands. Every array is ordered left, right. The two rubber fingertips report mean compression `normal_n` and signed downward load `downward_n` in newtons over the final 100 ms. Positive load indicates a downward pull on the finger. `normal_impulse_ns` integrates compression over the full command and settling time so a brief touch remains observable after release. These are idealized contact measurements from MuJoCo. The legacy `finger_contact_n` is the instantaneous sum over arm contacts. The actor receives no object labels or masses through the pad channel. The `--camera-only` switch hides object measurements and preserves robot sensors.

```bash
reasoning-bench run --task twin-pin --level 3 --interface servo \
  --model codex/gpt-6.3-astra --max-calls 8 --live
```

A model can batch commands and look again between batches. The default model budget is three calls per episode. The physical action budget is separate. Joint tracks expand the stroke budget by the number of waypoints in the longest available stroke. For a custom policy, use `--policy path.py:Class` or `--policy exec:COMMAND`. The harness calls `reset()` for each seed and `act(obs)` for one action at a time. Return one vector, an available stroke in hybrid mode, or `"stop"`. Add `--rgb` for the overhead image in `obs["rgb"]`.

The controller samples a minimum-jerk trajectory at 100 Hz and lengthens strokes to respect joint speed limits. Torque-limited drives track the interpolated targets. The nominal physics step is 2 ms. Twin Pin takes two substeps. Impact Relay, Elbow Route, Sliding Rack and Slot Turn take four. Combined hand contact above 120 N, or above 75 N for 8 ms, aborts the episode. Each command includes 300 ms of settling. Success requires physical contact during the episode, a released hand below 0.05 N and a goal state that holds continuously for a further 250 ms.

Numeric control requires withdrawal to a tool height of at least 165 mm for assemblies and 80 mm for the other fixtures. The gripper must stay clear throughout the final stability check. Older recordings without a `completion` field replay under the original release rule. The physical audit sums the measured vertical contact forces on each free part and checks them against its weight to within 1% at rest. It also integrates the sum of normal hand forces in N·s. This scalar measures cumulative contact loading, including opposing finger forces.

## Design loop

Run a bounded design experiment with a signed-in Codex CLI. API models can also fill each role. Choose a new output directory for each independent experiment.

```bash
reasoning-bench rsi --task design --model codex/gpt-6.3-astra \
  --rounds 4 --max-calls 5 --out runs/design
reasoning-bench rsi --task design --model codex/gpt-6.3-astra \
  --rounds 4 --max-calls 5 --out runs/design --resume
```

1. **Design.** The designer proposes a structure with three to five beams, masses, supports and required connections. A restricted schema excludes executable code. A separate planner checks stability during assembly and verifies that the Panda can build it. The actor never receives that plan.
2. **Act.** A fresh model session controls the simulated robot. If the attempt fails, the next trial gets the previous actions, observed outcome and an extra camera view. The seed stays fixed. A failed trial stays in the record.
3. **Check physics.** The evaluator repeats the commands at nominal and half time steps, checks an idle control and rejects warnings, external forces, missing contact, excessive speed, penetration over 2 mm or incomplete release. The privileged solution must pass these checks too.
4. **Review.** An isolated vision model judges realism from timed views and numerical evidence. An inspection request replays the same commands with extra views of the transfer and release. A `review_of` entry links back to the original round. No new actor decisions count for this step. The reviewer can veto the result. Acceptance needs a pass and at least 4/5 for both physics and visuals by default.
5. **Adapt.** Accepted trials advance through levels 1, 2 and 3, then move from hybrid to explicit joint commands. An accepted level-3 joint run completes that curriculum. Start with `--interface servo` for the harder track without suggested poses. Persistent design problems feed the critique back to the generator. A broken preset stops for repair so a new seed cannot hide the failure.

Use `--task relay-impact` to work on one preset, or `--task all` for all 16 lab presets. Tasks 01–04 retain their paired evaluation. The generator currently creates variations of load-bearing structures. The other lab families are implemented in code. The loop changes designs, evidence and control difficulty. It does not update model weights, rewrite the simulator or publish model output to GitHub.

Set `--designer` and `--reviewer` to separate provider/model IDs to change the models independently. By default the roles use isolated sessions of the same model. Keep settings identical on resume except for the number of additional rounds. Each task records `cycle.json` and per-round evidence. The command returns a nonzero exit code when the latest round for any selected task is unaccepted. Check `next.done` for completion and `next.blocked` for a preset awaiting repair.

Budget up to `rounds × (max_calls + 2)` model decisions per task for design, action and review. A provider can charge for each request. The loop ends at the round budget and can resume from disk.

## Measurements and limits

See the [Astra experiments, audits and failed attempts](../../docs/baselines/lab/). The [seed 1 run](../../docs/baselines/lab/astra.json) solved 15 of 16 level-3 episodes on the first attempt with hybrid control. Impact Relay required feedback. That small sample and the availability of named actions limit what the result says about spatial reasoning.

Reproduce the offline physics checks or play back the 49-command structure without a model key.

```bash
python tools/check_lab.py --seed 0 --out runs/reference.json
reasoning-bench replay docs/baselines/lab/development/five-beams-joints \
  --video runs/structure.mp4
```

To render a gallery view from a simulated trajectory, install Blender with Cycles and run from the repository root.

```bash
python tools/export_lab.py docs/baselines/lab/development/index-wheel \
  --seconds 6.4 --out runs/wheel.json
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/wheel.json --width 960 --samples 24 --view detail --out runs/wheel.png
```

Default policy and review images use MuJoCo with sampled directional lighting and depth-based ambient occlusion. With `rsi --renderer cycles` the critic also receives the last decision images, checked against their recorded SHA-256 digests. The interactive spectator and replay video use a faster single pass. Finger compliance, friction, fixture geometry and drive gains are estimates. Collision geometry is simplified and arm self-collision coverage is incomplete. Matching two simulation steps checks numerical sensitivity. Physical transfer still requires measurements on a real rig.
