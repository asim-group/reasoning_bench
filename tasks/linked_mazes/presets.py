"""Serial arm kinematic measurements, in meters and radians, for the benchmark.

The homes are benchmark choices. The seven angles follow the moving joints
in chain order. A fixed transform locates each end frame.

Franka Emika Panda, MuJoCo Menagerie franka_emika_panda/panda.xml, Git blob
9592be16b71b25b3591d4dc8aadc6343ede3b38b
https://github.com/google-deepmind/mujoco_menagerie/blob/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda/panda.xml
Apache-2.0, see third_party/franka.LICENSE. Adapted the joint frames and
limits through the hand mount to our RPY format. Fingers, assets, inertias
and actuator parameters are omitted. The benchmark supplies the tool.

Unitree G1, g1_29dof_with_hand_rev_1_0.urdf, Git blob
83d44feeef4e3660adfe4a4dac44b16054c10f91
https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf
Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
BSD-3-Clause https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE

Dyna Taku, dyna_taku/taku.xml, Git blob
81c332b388f37026196236b7256aecfe26d5e228
https://github.com/dyna-robotics/dyna_robot_description/blob/51d6bf87418fe8421cbbf97915b9be3bd775f86c/dyna_taku/taku.xml
Copyright (c) 2026 dyna robotics.
Apache-2.0 https://github.com/dyna-robotics/dyna_robot_description/blob/51d6bf87418fe8421cbbf97915b9be3bd775f86c/LICENSE
"""

from math import pi


def _joint(name, xyz, axis, lower, upper, rpy=(0.0, 0.0, 0.0)):
    return {
        "name": f"right_{name}_joint",
        "type": "fixed" if axis is None else "revolute",
        "xyz": [float(x) for x in xyz],
        "rpy": [float(a) for a in rpy],
        "axis": list(axis) if axis is not None else [1.0, 0.0, 0.0],
        "lower": lower,
        "upper": upper,
    }


_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)

PRESETS = {
    "panda": {
        "base_link": "link0",
        "ee_link": "hand",
        "home": [0.0, 0.5, 0.0, -2.4, 0.0, 2.9, pi / 4],
        "joints": [
            _joint("panda1", (0, 0, 0.333), _Z, -2.8973, 2.8973),
            _joint("panda2", (0, 0, 0), _Z, -1.7628, 1.7628, (-pi / 2, 0, 0)),
            _joint("panda3", (0, -0.316, 0), _Z, -2.8973, 2.8973, (pi / 2, 0, 0)),
            _joint("panda4", (0.0825, 0, 0), _Z, -3.0718, -0.0698, (pi / 2, 0, 0)),
            _joint("panda5", (-0.0825, 0.384, 0), _Z, -2.8973, 2.8973, (-pi / 2, 0, 0)),
            _joint("panda6", (0, 0, 0), _Z, -0.0175, 3.7525, (pi / 2, 0, 0)),
            _joint("panda7", (0.088, 0, 0), _Z, -2.8973, 2.8973, (pi / 2, 0, 0)),
            _joint("panda_hand", (0, 0, 0.107), None, 0.0, 0.0, (0, 0, -pi / 4)),
        ],
    },
    "g1": {
        "base_link": "torso_link",
        "ee_link": "right_hand_palm_link",
        "home": [-0.1, -0.3, 0.15, 0.0, 0.311920473, 0.050698860, -0.171222465],
        "joints": [
            _joint(
                "shoulder_pitch",
                (0.0039563, -0.10021, 0.24778),
                _Y,
                -3.0892,
                2.6704,
                rpy=(-0.27931, 0.000054949, 0.00019159),
            ),
            _joint(
                "shoulder_roll",
                (0, -0.038, -0.013831),
                _X,
                -2.2515,
                1.5882,
                rpy=(0.27925, 0, 0),
            ),
            _joint("shoulder_yaw", (0, -0.00624, -0.1032), _Z, -2.618, 2.618),
            _joint("elbow", (0.015783, 0, -0.080518), _Y, -1.0472, 2.0944),
            _joint("wrist_roll", (0.1, -0.00188791, -0.01), _X, -1.972222054, 1.972222054),
            _joint("wrist_pitch", (0.038, 0, 0), _Y, -1.614429558, 1.614429558),
            _joint("wrist_yaw", (0.046, 0, 0), _Z, -1.614429558, 1.614429558),
            _joint("hand_palm", (0.0415, -0.003, 0), None, 0.0, 0.0),
        ],
    },
    "taku": {
        "base_link": "torso_body_link",
        "ee_link": "right_ee_fk_target_frame",
        "home": [-0.2, -0.7, 0.7, -1.3, 0.660772636, 0.307249931, 1.083840086],
        "joints": [
            _joint("shoulder_pitch", (0, -0.105, 0.243), _Y, -3.194650663, 1.119820701),
            _joint("shoulder_roll", (0, -0.085, 0), _X, -2.418747091, 0.284314135),
            _joint("shoulder_yaw", (0, 0, -0.125), _Z, -2.021248353, 2.006744667),
            _joint("elbow", (0.015, 0, -0.125), _Y, -2.286381320, 0.056653388),
            _joint("wrist_yaw", (-0.01, 0, -0.1025), _Z, -2.002939850, 1.988052191),
            _joint("wrist_pitch", (0, 0, -0.1525), _Y, -1.004227545, 1.157589626),
            _joint("wrist_roll", (0.0285, 0, 0), _X, -1.575683249, 1.577254045),
            # The MJCF fixes the target body to the wrist. Its quaternion in
            # wxyz order is (0.7071055, 0, 0, -0.7071081). Assign a joint name here.
            _joint(
                "ee_fk_target",
                (-0.02852, 0, -0.088527),
                None,
                0.0,
                0.0,
                rpy=(0, 0, -1.570800003750061),
            ),
        ],
    },
}
