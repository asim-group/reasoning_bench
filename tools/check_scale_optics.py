"""Measure visible displacement and actual separation on Scale Transfer replays."""

import argparse
import json
from contextlib import closing
from io import BytesIO
from math import radians, tan
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.experiment import picture
from lab.scale_transfer import CAMERAS, MARKS, Transfer, build, fixture
from PIL import Image

from examples.scale_transfer import SLOPE as ANGLE
from examples.scale_transfer import pitch, plug_score


def project(cam, x):
    eye = np.fromstring(cam["pos"], sep=" ")
    right, up = np.fromstring(cam["xyaxes"], sep=" ").reshape(2, 3)
    p = np.asarray(x) - eye
    d = p @ np.cross(up, right)
    return (
        np.array([256, 256])
        + 256 / tan(radians(float(cam["fovy"]) / 2)) * np.array([p @ right, -p @ up]) / d
    )


def local(r, y, z, a=ANGLE):
    return np.array((0.0, 0.10, 0.18)) + pitch(a) @ np.array([0.001 * r, 0.001 * y, 0.001 * z])


def separation(cam, r, gap):
    p = project(cam, local(r, -25, 8.5 + gap))
    u = project(cam, local(r, -33, 12.6))
    v = project(cam, local(r + 20, -33, 12.6))
    d = v - u
    return ((u - p)[1] * d[0] - (u - p)[0] * d[1]) / np.linalg.norm(d)


def scan(cam, rs, zs):
    rs, zs = np.meshgrid(rs, zs)
    lu = np.fromstring(cam["xyaxes"], sep=" ").reshape(2, 3)
    eye = np.fromstring(cam["pos"], sep=" ")
    q = (
        np.stack((rs, np.full_like(rs, -25), zs + 8.5), axis=2) @ pitch(ANGLE).T / 1000
        + np.array((0.0, 0.10, 0.18))
        - eye
    )
    f = 256 / np.tan(np.deg2rad(float(cam["fovy"]) / 2))
    x = 255.5 + f * (q @ lu[0]) / (q @ np.cross(lu[1], lu[0]))
    y = 255.5 - f * (q @ lu[1]) / (q @ np.cross(lu[1], lu[0]))
    return x, y


def sample(rgb, x, y):
    i, j = x.astype(int), y.astype(int)
    a = x - i
    b = y - j
    return (1 - b) * ((1 - a) * rgb[j, i] + a * rgb[j, i + 1]) + b * (
        (1 - a) * rgb[j + 1, i] + a * rgb[j + 1, i + 1]
    )


def read_gap(pic):
    cam = CAMERAS["side"]
    # A horizontal sweep at 22 mm height locates the contiguous neutral silver face.
    radius = np.arange(35, 244, 0.5)
    x, y = scan(cam, radius, np.array([20.0, 22.0, 24.0]))
    sample_rgb = np.stack([sample(pic[:, :, i], x, y) for i in range(3)], axis=2).mean(axis=0)
    gray = (sample_rgb.mean(axis=1) > 78) & (np.ptp(sample_rgb, axis=1) < 50)
    u = np.nonzero(gray)[0]
    groups = np.split(u, np.where(np.diff(u) > 4)[0] + 1)
    g = max(groups, key=lambda t: len(t))
    center = 0.5 * (radius[g[0]] + radius[g[-1]])
    width = radius[g[-1]] - radius[g[0]]
    r = np.linspace(center - 15, center + 15, 61)
    h = np.arange(0.1, 22.1, 0.05)
    vals = sample(pic.mean(axis=2), *scan(cam, r, h))
    line = np.median(vals, axis=1)
    low = np.nonzero(line < 65)[0][0]
    i = np.nonzero(line[low:] >= 90)[0][0] + low
    cross = h[i - 1] + 0.05 * (90 - line[i - 1]) / (line[i] - line[i - 1])
    return center, width, cross


def span(items, digits=3):
    return [round(float(f(items)), digits) for f in (min, max)]


def evaluate(folder):
    def load(seed, index, view):
        data = images[seed, index, view]
        with Image.open(BytesIO(data)) as frame:
            return np.array(frame, dtype=float)

    images = {}
    captures = [
        capture(seed, folder / f"scale-transfer-{seed:04}" / "episode.json", images)
        for seed in range(16)
    ]

    top = CAMERAS["top"]
    side = CAMERAS["side"]
    expected = {mark: project(top, local(-mark, 0, 58.18)) for mark in MARKS}
    projected = np.array([expected[m] for m in sorted(MARKS)])
    spacings = np.linalg.norm(np.diff(projected, axis=0), axis=1)
    rows, cols = np.mgrid[0:512, 0:512]
    centers = []
    caps = []
    differences = []
    correct = []
    stages = []
    record = []
    for seed in range(16):
        mark, _ = fixture(seed)
        pic = load(seed, 0, "top")
        if seed % 2 == 0:
            differences.extend(
                [np.max(abs(load(seed, 0, v) - load(seed + 1, 0, v))) for v in ("top", "side")]
            )
        r, g, b = pic.transpose(2, 0, 1)
        cx, cy = expected[mark]
        mask = (r - b > 50) & (g - b > 20) & ((rows + 0.5 - cy) ** 2 + (cols + 0.5 - cx) ** 2 < 45)
        centroid = np.array([np.mean(cols[mask] + 0.5), np.mean(rows[mask] + 0.5)])
        caps.append(mask.sum())
        centers.append(np.linalg.norm(centroid - expected[mark]))
        scores = sorted((plug_score(pic, m), m) for m in MARKS)
        correct.append(mark == scores[-1][1])
        trajectory, events = captures[seed]
        assert trajectory["cam"] == CAMERAS
        r = {x["name"]: x for x in trajectory["rows"]}
        assert all(not x["error"] for x in r.values())
        outcome = trajectory["result"]
        assert outcome["lifted"] and outcome["dwell_ms"] >= 600 and outcome["peak_mat_20ms_n"] < 5
        assert round(events[0]["gap"], 4) == outcome["release_gap_mm"]
        assert [x["name"] for x in events] == ["free", "touch"]
        path = [r[i] for i in [14, 15, 16]] + events
        phys = np.array([it["gap"] for it in path])
        profiles = np.array([read_gap(load(seed, it["name"], "side")) for it in path])
        edge = profiles[:, 2]
        # Use the same image location in all frames to report motion normal to the projected ruler.
        target = r[16]["target"]
        anchor = float(np.median(profiles[:, 0]))
        px = np.array([separation(side, anchor, v) for v in edge])
        stages.append(
            {
                "physics": phys,
                "edge": edge,
                "px": px,
                "flight": outcome["flight_ms"],
                "target": target,
            }
        )
        record.append(
            [
                seed,
                round(float(target), 1),
                round(float(phys[3]), 4),
                int(outcome["flight_ms"]),
                round(float(px[1] - px[2]), 3),
                round(float(px[3] - px[4]), 3),
            ]
        )
    phys, edge, px = [np.stack([v[name] for v in stages]) for name in ("physics", "edge", "px")]
    return {
        "scope": "Scale Transfer, Panda, level 3, seeds 0 through 15. Physical replay of 16 recorded servo trajectories. Optical validation only.",
        "renderer": f"MuJoCo {mj.__version__}, lab.experiment.picture, two 512 by 512 perspective RGB views. Scene poses follow lab.cameras.camera_data. Only RGB was read.",
        "cameras": CAMERAS,
        "reset": {
            "view_pairs": 16,
            "mass_twin_pairs": 8,
            "max_absolute_rgb_difference_across_mass_twins": int(max(differences)),
            "reference_locations_mm": sorted(MARKS),
            "adjacent_plug_center_separation_px": span(spacings),
            "brass_pixel_count": list(map(int, span(caps))),
            "max_brass_centroid_error_px": round(float(max(centers)), 3),
            "correct_top_only_reference_reads": sum(correct),
            "method": "Compare decoded top and side RGB in each twin pair. Rank all eight public distances by examples.scale_transfer.plug_score using top alone. Independently check the brass centroid within 6.71 px of the projected cap center at a beam angle of -18 degrees using R-B > 50 and G-B > 20.",
        },
        "side_approach": {
            "decision_frames": 48,
            "commands": [14, 15, 16],
            "physical_gaps_mm": [span(phys[:, i]) for i in range(3)],
            "last_lowering_physical_mm": span(phys[:, 1] - phys[:, 2]),
            "last_lowering_rgb_px": span(px[:, 1] - px[:, 2]),
            "last_lowering_max_absolute_error_mm": round(
                float(np.max(abs((edge[:, 1] - edge[:, 2]) - (phys[:, 1] - phys[:, 2])))), 3
            ),
            "monotone_lowerings": int(np.sum((px[:, 0] > px[:, 1]) & (px[:, 1] > px[:, 2]))),
            "method": "At -18 degrees, project a grid onto the nominal front face 25 mm toward the camera. Locate the broad silver region 20 to 24 mm above the mat. Across its central 30 mm, find where median RGB intensity first rises through 90 after the dark mat. Compare edge displacement perpendicular to the projected ruler at the median detected center with the physical change in lowest-corner clearance.",
        },
        "release": {
            "diagnostic_frames": 32,
            "placements_mm": span([s["target"] for s in stages]),
            "unsupported_gap_mm": span(phys[:, 3], 4),
            "flight_ms": list(map(int, span([s["flight"] for s in stages]))),
            "free_to_contact_edge_displacement_px": span(px[:, 3] - px[:, 4]),
            "positive_observed_drops": int(np.sum(px[:, 3] > px[:, 4])),
            "method": "Render a diagnostic side frame at first loss of pad force after lift and another at first mat load using the 1 ms Transfer monitor. Compare the same silver-edge measurement between those two frames. Physical gap uses the lowest rotated corner, measured by Transfer.relative.",
        },
        "limitations": [
            "Release and landing occur between policy observations. Diagnostic frames were withheld from the policy.",
            "The bevel and the front rail offset the visible edge. Use relative motion for this check. Subpixel motion cannot establish absolute clearance or certify contact from one image.",
            "The moving wrist can overlap dial ticks. The left reference is read at reset. These RGB measurements apply to the stated MuJoCo camera settings.",
        ],
        "columns": [
            "seed",
            "target_mm",
            "unsupported_gap_mm",
            "flight_ms",
            "last_lowering_rgb_px",
            "free_to_contact_rgb_px",
        ],
        "samples": record,
    }


def capture(seed, replay, images):
    """Use one real trajectory both for decision frames and for the two inter-frame checks."""
    actions = [row["action"] for row in json.loads(replay.read_text())["trajectory"]]
    with closing(Trial(build(seed, 3))) as t:
        monitor = Transfer(t)
        snaps = []
        extra = []

        def record(key, output):
            pos, gap = monitor.relative()
            for view in ("top", "side") if key == 0 else ("side",):
                images[seed, key, view] = picture(t, view)
            output.append(
                {"name": key, "gap": gap * 1000, "pos": (pos * 1000).tolist(), "error": t.error}
            )

        def tick(trial):
            monitor(trial)
            if trial.ticks == monitor.release:
                record("free", extra)
            if trial.ticks == monitor.landed:
                record("touch", extra)

        t.on_step = tick
        record(0, snaps)
        for i, command in enumerate(actions, 1):
            t.act(command)
            if t.error:
                raise ValueError(t.error)
            if i in (14, 15, 16):
                record(i, snaps)
        for row in snaps:
            row["target"] = 100 * fixture(seed)[0] / fixture(seed)[1]
        monitor.wait_for_rest(t)
        if t.error:
            raise ValueError(t.error)
        return {"cam": CAMERAS, "rows": snaps, "result": monitor.result()}, extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Scale Transfer Policy run with seeds 0 through 15"
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder), indent=2, allow_nan=False))
