# Robot selection

```bash
reasoning-bench robots
reasoning-bench run --task marble-maze --robot g1 --policy oracle
reasoning-bench run --task marble-maze --robot taku --policy oracle
reasoning-bench run --task linked-mazes --urdf examples/cartesian.urdf --policy oracle
```

| Selector | Linked Mazes and Blind Keys | Marble Maze |
| --- | --- | --- |
| `carriage` | Reference mechanism | Two ideal tool stages |
| `g1` | Unitree right arm, default for Linked Mazes | Default. Fixed G1 torso, head, two seven-joint arms and grippers |
| `taku` | Dyna right-arm chain | Two seven-joint arms and a simplified torso |
| `panda` | Franka Panda arm, default for Blind Keys | Two independently mounted Panda arms |
| `yam`, `wx250s` | Original arm and gripper on Linked Mazes | Two identical arms with original meshes and inertias |
| `so101` | Original five-joint follower on Linked Mazes | Two followers, requires `--passive-pitch` to tilt both ways |
| `urdf` | Selected serial chain | Mirrored by default, or two copies with `--pairing identical` |

## Manufacturer models for the two mazes

The [native arm guide](../examples/arms/) shows the original meshes, pinned upstream files, controller assumptions and results. The three names are CLI shortcuts for bundled URDFs. The same files supplied via `--urdf` activate the same MuJoCo importer. Each uses the vendor link inertias, arm joint limits and gripper geometry. Finger openings stay fixed and task-specific latches provide the coupling. Blind Keys still requires its probe.

## Default robot descriptions

The [presets](../reasoning_bench/presets.py) read the default arms from the URDF files below. Both files ship with the Python package and resolve their visual meshes locally. They describe the benchmark's kinematics, with synthetic inertias and placeholder effort and speed limits. MuJoCo adds the task tools, contact shapes and actuators when the episode starts. Use the manufacturer descriptions for hardware deployment.

| Default task | Model | Base | End effector |
| --- | --- | --- | --- |
| Linked Mazes | [G1 upper body](../reasoning_bench/assets/g1/g1.urdf) | `torso_link` | `right_hand_palm_link` |
| Marble Maze | [G1 upper body](../reasoning_bench/assets/g1/g1.urdf) | `torso_link` | `left_hand_palm_link` and `right_hand_palm_link` |
| Blind Keys | [Panda arm](../reasoning_bench/assets/panda/panda.urdf) | `link0` | `hand` |

For Marble Maze the simulator mirrors the right chain at the fixed torso. [Regression tests](../tests/test_bundled_urdf.py) compare the left chain with its URDF branch and verify the arm identities used in earlier runs. Taku uses its [MJCF-derived joint measurements](../reasoning_bench/presets.py) and simplified visual geometry. Pass `--robot carriage` to reproduce earlier experiments without an arm.

To load the same chains through the custom URDF interface, run from the repository root. The home poses are in radians.

```bash
reasoning-bench run --task linked-mazes --policy oracle \
  --urdf reasoning_bench/assets/g1/g1.urdf --ee-link right_hand_palm_link \
  --home=-0.1,-0.3,0.15,0,0.311920473,0.05069886,-0.171222465
reasoning-bench run --task blind-keys --policy sense \
  --urdf reasoning_bench/assets/panda/panda.urdf \
  --home=0,0.5,0,-2.4,0,2.9,0.7853981633974483
```

The runner records `urdf` as a separate robot identity even when the joint chain matches a preset. For ordinary comparisons, omit `--robot` to use the task default or name a preset explicitly.

## Control model

A damped least-squares IK solver drives joint position servos in MuJoCo. Measurement comes from the moving mechanism. Only the task fixtures and tools participate in the scored contacts. Link inertias, servo gains, rigid tool attachments and home postures are benchmark choices. The fixed-base simulations do not model self-collision, free locomotion or dexterous finger contact.

## Compare embodiments

```bash
reasoning-bench run --task marble-maze --policy oracle --robots g1 taku panda --out runs/arms
reasoning-bench report runs/arms/panda
reasoning-bench replay runs/arms/taku
```

The same command works with `linked-mazes` or `blind-keys`. Replace `oracle` with your own policy. The runner uses the same cases, order, track, prompt and observation settings for each preset. `comparison.json` contains separate metrics per robot. Each subfolder is a standalone run. Class-based policies and external workers start fresh for each robot. An imported function can retain module-level state, so use a class for a stateful policy.

G1, Taku and Panda each control seven joints on Linked Mazes and Blind Keys, or two groups of seven for Marble Maze. The policy operates in task coordinates. A controller maps these actions to joint targets. The two-handed task exposes each grip and lift separately. Blind Keys standardizes the pressing motion to isolate sensory inference. Linked Mazes requires rotating and translating a rigid tool. These experiments measure the interaction between planning and arm execution with fixed tools. They do not measure independently actuated fingers.

### Scripted checks

Each cell counts episodes solved out of the same two smoke cases. Follow the links for joint counts, peak contact force and per-robot scores. The maze controllers have access to the layout. The Blind Keys controller uses the measured force response. These checks verify reach and control on the smoke pair. They do not rank trained policies.

| Task and controller | G1 | Taku | Panda |
| --- | ---: | ---: | ---: |
| [Linked Mazes, discrete oracle](baselines/arms-linked.json) | 2/2 | 2/2 | 2/2 |
| [Linked Mazes, continuous oracle](baselines/arms-continuous.json) | 2/2 | 2/2 | 2/2 |
| [Marble Maze, two-handed oracle](baselines/arms-marble.json) | 2/2 | 2/2 | 2/2 |
| [Blind Keys, sense](baselines/arms-keys.json) | 2/2 | 2/2 | 2/2 |

## A custom arm

Start with `reasoning-bench inspect-urdf robot.urdf`. The [tested arm examples](../examples/arms/) include the I2RT YAM, Trossen WidowX 250 6DOF and SO-101, with reproducible commands, source descriptions and limits.

```bash
reasoning-bench inspect-urdf robot.urdf --base-link torso --ee-link wrist
reasoning-bench run --task linked-mazes --policy oracle --robot urdf \
  --urdf robot.urdf --base-link torso --ee-link wrist \
  --home=0,-0.5,0,1.2,0,0.2,0 --out runs/arm
```

For files outside the three verified models, supply an expanded URDF. The base defaults to the root. Specify an end-effector link for branching chains. The [reader](../reasoning_bench/urdf.py) accepts fixed, revolute, continuous and prismatic joints on the selected path. It skips unrelated branches and does not load external meshes or plugins. Mimic, planar and floating joints on the selected path are unsupported.

Set one home value per moving joint from base to tip, in metres or radians. If omitted, the reader selects zero when there is at least 5% joint clearance on both sides, otherwise the midpoint. The home pose defines the mount and wrist orientation. Use a bent, nonsingular configuration with travel to spare. Continuous joints use a ±2π simulation range. Only the selected kinematic chain and its position limits are imported. The motors and physical parameters use benchmark defaults. The single-arm Panda configuration uses higher servo gains to settle its longer links within the same action period.

The [example gantry](../examples/cartesian.urdf) supports XY and yaw for Linked Mazes. Blind Keys needs vertical travel as well as XY. Marble Maze requires a pair of wrists capable of coordinated lifting and tilting. An incompatible initial pose raises a configuration error. Losing reach during an action ends the episode with `ik_failure`.

The normalized chain and its SHA-256 identity travel with the run. Replay uses that record and requires no local URDF. For Marble Maze the task protocol specifies how the second chain is constructed.

## Attribution

Benchmark code is [MIT licensed](../LICENSE). The G1 measurements and [visual meshes](../reasoning_bench/assets/g1/) come from Unitree Robotics under the [BSD 3-Clause license](../third_party/unitree.LICENSE). Taku measurements come from Dyna Robotics under the [Apache 2.0 license](../third_party/dyna.LICENSE). The homes, grippers, paired assembly and controller are benchmark-specific adaptations.

The [Franka Panda meshes](../reasoning_bench/assets/panda/) come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda) under the [Apache 2.0 license](../third_party/franka.LICENSE).
