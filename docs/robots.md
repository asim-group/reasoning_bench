# Robot selection

Run `reasoning-bench robots` to see the defaults and available arms. Omit `--robot` to use the setup pictured in the [task directory](../tasks/).

## Default robot descriptions

| Task | Default arm and URDF | Base | End effector |
| --- | --- | --- | --- |
| [Linked Mazes](../tasks/linked_mazes/) | [Trossen WidowX 250](../reasoning_bench/assets/wx250s/wx250s.urdf) · 6 joints | `wx250s/base_link` | `wx250s/ee_arm_link` |
| [Marble Maze](../tasks/marble_maze/) | [Two SO-101 followers](../reasoning_bench/assets/so101/so101.urdf) · 2 × 5 joints | `base_link` | `gripper_link` on each arm |
| [Blind Keys](../tasks/blind_keys/) | [Franka Panda](../reasoning_bench/assets/panda/panda.urdf) · 7 joints | `link0` | `hand` with a probe |

The three URDFs and their visual meshes ship in the Python package. These explicit selections reproduce the defaults.

```bash
reasoning-bench run --task linked-mazes --robot wx250s --policy oracle
reasoning-bench run --task marble-maze --robot so101 --policy oracle
reasoning-bench run --task blind-keys --robot panda --policy sense
```

| Selector | Linked Mazes | Marble Maze | Blind Keys |
| --- | --- | --- | --- |
| `wx250s` | **Default** | Two WidowX arms | — |
| `so101` | Single follower | **Default** with passive handle pivots | — |
| `yam` | I2RT YAM v1 | Two YAM arms | — |
| `panda` | Single Panda | Two independently mounted Pandas | **Default** |
| `taku` | Dyna arm | Two arms on a shared fixed mount | Dyna arm with probe |
| `carriage` | Directly driven guide | Two ideal tool stages | Directly driven probe |
| `--urdf PATH` | Selected chain | Mirrored chain or two copies with `--pairing identical` | Selected chain with probe |

## Manufacturer models for the two mazes

The [native arm guide](../examples/arms/) shows the original meshes, pinned upstream files, controller assumptions and results. The `yam`, `wx250s` and `so101` selectors use the manufacturer's link inertias, joint limits and gripper geometry. Finger openings stay fixed and the simulator couples each tool to the task fixture. Blind Keys requires a pressing probe.

Marble Maze mounts two identical copies of each manufacturer arm. The SO-101 has five powered joints per arm. Its handle pivots supply the extra pitch freedom needed to tilt the tray. Both the default setup and `--robot so101` enable these pivots. When using the SO-101 file directly, pass `--passive-pitch` to select the same grasp.

```bash
reasoning-bench run --task linked-mazes --policy oracle --urdf examples/arms/wx250s.urdf
reasoning-bench run --task marble-maze --policy oracle --urdf examples/arms/so101.urdf --passive-pitch
```

The runner records these arms as `robot: urdf`. In `run.json`, `arm.native` identifies the model and `arm.asset_sha256` identifies its files. Compare `robot_sha256` to check the full configuration, including the grasp.

## Control model

The policy acts in task coordinates. A damped least-squares IK solver drives joint position servos in MuJoCo. Linked Mazes requires rotating and translating a rigid tool. Marble Maze exposes each grip and lift separately. Blind Keys standardizes the pressing motion to isolate sensory inference.

Only the task fixtures and tools participate in scored contacts. The [Panda and Taku presets](../reasoning_bench/presets.py) use simplified dynamics and benchmark-specific tools. The Panda uses an adapted URDF and Taku uses joint measurements from its MJCF. All arms use fixed bases. The simulation omits arm self-collision and dexterous finger contact.

## Compare embodiments

```bash
reasoning-bench run --task marble-maze --policy oracle --robots wx250s so101 panda taku --out runs/arms
reasoning-bench report runs/arms/so101
reasoning-bench replay runs/arms/wx250s
reasoning-bench run --task blind-keys --policy sense --robots panda taku --out runs/probes
```

Replace the built-in controller with your own policy. The runner uses the same cases, order, track, prompt and observation settings for each arm. `comparison.json` contains separate metrics per robot. Each subfolder is a standalone run. Class-based policies and external workers start fresh for each robot. An imported function can retain module-level state, so use a class for a stateful policy.

### Scripted checks

Each cell counts episodes solved out of the same two smoke cases. Follow the links for joint counts, peak contact force and per-robot scores. The maze controllers have access to the layout. The Blind Keys controller uses the measured force response. These checks verify reach and control on the smoke pair.

| Task and controller | WidowX 250 | SO-101 | Panda | Taku |
| --- | ---: | ---: | ---: | ---: |
| [Linked Mazes, discrete oracle](baselines/arms-linked.json) | 2/2 | 2/2 | 2/2 | 2/2 |
| [Linked Mazes, continuous oracle](baselines/arms-continuous.json) | 2/2 | 2/2 | 2/2 | 2/2 |
| [Marble Maze, two-arm oracle](baselines/arms-marble.json) | 2/2 | 2/2 | 2/2 | 2/2 |
| [Blind Keys, sense](baselines/arms-keys.json) | — | — | 2/2 | 2/2 |

## A custom arm

Start with `reasoning-bench inspect-urdf robot.urdf`. The [tested arm examples](../examples/arms/) include the I2RT YAM, Trossen WidowX 250 6DOF and SO-101, with reproducible commands, source descriptions and limits.

```bash
reasoning-bench inspect-urdf robot.urdf --base-link base_link --ee-link wrist
reasoning-bench run --task linked-mazes --policy oracle --robot urdf \
  --urdf robot.urdf --base-link base_link --ee-link wrist \
  --home=0,-0.5,0,1.2,0,0.2,0 --out runs/arm
```

For files outside the three verified models, supply an expanded URDF. The base defaults to the root. Specify an end-effector link for branching chains. The [reader](../reasoning_bench/urdf.py) accepts fixed, revolute, continuous and prismatic joints on the selected path. It skips unrelated branches and does not load external meshes or plugins. Mimic, planar and floating joints on the selected path are unsupported.

Set one home value per moving joint from base to tip, in metres or radians. If omitted, the reader selects zero when there is at least 5% joint clearance on both sides, otherwise the midpoint. The home pose defines the mount and wrist orientation. Use a bent, nonsingular configuration with travel to spare. Continuous joints use a ±2π simulation range. Only the selected kinematic chain and its position limits are imported. The motors and physical parameters use benchmark defaults. The single-arm Panda configuration uses higher servo gains to settle its longer links within the same action period.

The [example gantry](../examples/cartesian.urdf) supports XY and yaw for Linked Mazes. Blind Keys needs vertical travel as well as XY. Marble Maze requires a pair of wrists capable of coordinated lifting and tilting. An incompatible initial pose raises a configuration error. Losing reach during an action ends the episode with `ik_failure`.

The normalized chain and its SHA-256 identity travel with the run. Replay uses that record and requires no local URDF. For Marble Maze the task protocol specifies how the second chain is constructed.

## Attribution

Benchmark code is [MIT licensed](../LICENSE). The [manufacturer arm guide](../examples/arms/) links to the original YAM, WidowX and SO-101 models and their licenses. Taku measurements come from Dyna Robotics under the [Apache 2.0 license](../third_party/dyna.LICENSE). The homes, task tools, paired assembly and controller are benchmark-specific adaptations.

The [Franka Panda meshes](../reasoning_bench/assets/panda/) come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda) under the [Apache 2.0 license](../third_party/franka.LICENSE).
