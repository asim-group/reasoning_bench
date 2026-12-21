"""Compare the effective Panda palm collision surface to the visible triangles."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from lab import palm
from lab.core import PANDA, scene
from lab.scale_transfer import build

from reasoning_bench.meshes import mesh_assets
from tools.audit_rail_pads import distances_mm

RADIUS = 0.0025


def fixture(profile):
    """Isolate the production hand colliders at the origin and add a spherical probe."""
    spec = build(208, 3)
    spec.palm_profile = profile
    source = ET.fromstring(scene(spec))
    root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    world = root.find("worldbody")
    for geom in source.findall(".//body[@name='hand']/geom[@contype='16']"):
        world.append(geom)
        root.find("asset").append(source.find(f"asset/mesh[@name='{geom.get('mesh')}']"))
    body = ET.SubElement(world, "body", mocap="true")
    ET.SubElement(body, "geom", name="probe", type="sphere", size=str(RADIUS))
    return mj.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"), assets=mesh_assets(PANDA)
    )


def approach(model, data, side, y, z):
    """Advance by at most the free distance until first contact on the palm flank."""
    probe = model.geom("probe").id
    x = 0.075
    for _ in range(500):
        data.mocap_pos[0] = (side * x, y / 1000, z / 1000)
        mj.mj_fwdPosition(model, data)
        gap = min(mj.mj_geomDistance(model, data, probe, i, 0.15, None) for i in range(probe))
        if gap <= 5e-8:
            return data.mocap_pos[0].copy()
        x -= gap
        if x < 0:
            break
    raise ValueError(f"No contact on flank {side} at {y}, {z} mm")


def measure(profile, positions):
    model = fixture(profile)
    data = mj.MjData(model)
    centers = np.array(
        [approach(model, data, side, y, z) for side in (-1, 1) for y, z in positions]
    )
    meshes = mesh_assets(PANDA)
    surface = np.concatenate([palm._triangles(meshes[name + ".stl"]) for name, _, _ in palm.LAYERS])
    return distances_mm(centers, surface / 1000) - 1000 * RADIUS


def report():
    positions = np.random.default_rng(1002).uniform([-85, 1], [85, 60], size=(320, 2))
    result = {
        "scope": "A 2.5 mm radius probe approaches along both local X directions. "
        "At first collision measure the gap to the nearest visible triangle. "
        "Positive means early. The test covers the palm flanks in simulation only.",
        "mujoco": mj.__version__,
        "seed": 1002,
    }
    for profile in (None, palm.PROFILE):
        gaps = measure(profile, positions)
        result[profile or "urdf"] = {
            "probes": len(gaps),
            "within_1_mm": int(np.count_nonzero(abs(gaps) <= 1)),
            "early_over_2_mm": int(np.count_nonzero(gaps > 2)),
            "gap_mm_min_median_p95_max": np.percentile(gaps, [0, 50, 95, 100]).round(6).tolist(),
            "worst_yz_mm": positions[gaps.argmax() % len(positions)].round(6).tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(report(), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)
