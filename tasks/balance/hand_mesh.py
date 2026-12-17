"""Franka hand and finger visuals in the original URDF body frames."""

from reasoning_bench.meshes import panda_visuals


def visuals(root, hand, fingers):
    asset = root.find("asset")
    panda_visuals(asset, hand, "panda_hand")
    panda_visuals(asset, fingers[1], "panda_leftfinger")
    panda_visuals(asset, fingers[-1], "panda_rightfinger")
