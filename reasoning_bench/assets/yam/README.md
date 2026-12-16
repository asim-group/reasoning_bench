# I2RT YAM v1

The [URDF](yam.urdf) and all nine STL files it references are unmodified
copies of [I2RT Robotics' YAM v1 model](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robot_models/arm/yam/v1)
at commit `efd1e43186abfc5a9659d8d50823dbc900198447`. Copyright (c)
I2RT Robotics. Distributed under the [MIT license](../../../third_party/i2rt.LICENSE).
The upstream [model notes](https://github.com/i2rt-robotics/i2rt/blob/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robot_models/arm/yam/v1/README.md)
describe the arm frames and source units.

## Loading the model

The six revolute joints connect `base` to `gripper`. Two additional prismatic
joints move `tip_left` and `tip_right`. Select `gripper` as the endpoint to
extract the six-axis chain. The URDF references its meshes through the
relative `assets/` directory. Preserve each visual's local translation and
roll, pitch and yaw when attaching the meshes. The CAD geometry uses metres.

For direct visual inspection in MuJoCo, use `discardvisual="false"` and
`strippath="false"` in the compiler settings on an in-memory copy of the
URDF. This loads all nine visual meshes, totalling 149,642 triangles. The
URDF supplies no collision shapes. Its mesh colours are the source CAD
colours. Rendering the fingers does not establish physical grasp contact.

## Verification

Each file matches its Git blob identifier at the pinned revision.

| File | Git blob SHA-1 |
| --- | --- |
| `yam.urdf` | `1858b64452ce26ae22092d923dd750d05accb6c3` |
| `assets/base.stl` | `955c80407cc613de411584fd5112d128392134fe` |
| `assets/link1.stl` | `7ec0bfe6cee11485899d69271443bf38d7f06c8c` |
| `assets/link2.stl` | `9db155790271a19ac05031065ef046b0355422f5` |
| `assets/link3.stl` | `acf2253c075418a68f5c5cc3672778bbb3afc18a` |
| `assets/link4.stl` | `df1219d87ac93a959fbc27d6ed194020c8bea8c2` |
| `assets/link5.stl` | `a8e934f5ec92a811855fae04adbc43412c93f401` |
| `assets/gripper.stl` | `821244197fb53802aaaff358d700dd210657954b` |
| `assets/tip_left.stl` | `ad6a45d5742d58f1979a2352fb762dbafe36973e` |
| `assets/tip_right.stl` | `35df2ee25167299b9eee1c76f7a36ce91525b82b` |
