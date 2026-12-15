# Robot selection

```bash
reasoning-bench robots
reasoning-bench run --task marble-maze --robot g1 --policy oracle
reasoning-bench run --task marble-maze --robot taku --policy oracle
reasoning-bench run --task linked-mazes --urdf examples/cartesian.urdf --policy oracle
```

| Selector | Linked Mazes and Blind Keys | Marble Maze |
| --- | --- | --- |
| `carriage` | Default reference mechanism | Two ideal tool stages |
| `g1` | Unitree right-arm chain | Default. Fixed G1 torso, head, two seven-joint arms and grippers |
| `taku` | Dyna right-arm chain | Two seven-joint arms and a simplified torso |
| `urdf` | Selected serial chain | A mirrored pair of the selected chain |

The [presets](../tasks/linked_mazes/presets.py) store numeric joint origins, axes and limits. A damped least-squares IK solver drives joint position servos in MuJoCo. Measurement comes from the moving mechanism. Only the task fixtures and tools participate in the scored contacts. Link inertias, servo gains, rigid tool attachments and home postures are benchmark choices. The fixed-base simulations do not model self-collision, free locomotion or dexterous finger contact.

## A custom arm

```bash
reasoning-bench run --task linked-mazes --policy oracle --robot urdf \
  --urdf robot.urdf --base-link torso --ee-link wrist \
  --home=0,-0.5,0,1.2,0,0.2,0 --out runs/arm
```

Supply an expanded URDF. The base defaults to the root. Specify an end-effector link for branching chains. The [reader](../tasks/linked_mazes/urdf.py) accepts fixed, revolute, continuous and prismatic joints on the selected path. It skips unrelated branches and does not load external meshes or plugins. Mimic, planar and floating joints on the selected path are unsupported.

Set one home value per moving joint from base to tip, in metres or radians. If omitted, the reader selects zero when there is at least 5% joint clearance on both sides, otherwise the midpoint. The home pose defines the mount and wrist orientation. Use a bent, nonsingular configuration with travel to spare. Continuous joints use a ±2π simulation range. Only the selected kinematic chain and its position limits are imported. The motors and physical parameters remain standardized.

The [example gantry](../examples/cartesian.urdf) supports XY and yaw for Linked Mazes. Blind Keys needs vertical travel as well as XY. Marble Maze requires a pair of wrists capable of coordinated lifting and tilting. An incompatible initial pose raises a configuration error. Losing reach during an action ends the episode with `ik_failure`.

The normalized chain and its SHA-256 identity travel with the run. Replay uses that record and requires no local URDF. For Marble Maze the task protocol specifies how the second chain is constructed.

## Attribution

Benchmark code is [MIT licensed](../LICENSE). The G1 measurements and [visual meshes](../tasks/marble_maze/g1/) come from Unitree Robotics under the [BSD 3-Clause license](../third_party/unitree.LICENSE). Taku measurements come from Dyna Robotics under the [Apache 2.0 license](../third_party/dyna.LICENSE). The homes, grippers, paired assembly and controller are benchmark-specific adaptations.
