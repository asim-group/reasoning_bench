"""Read the Gimbal end camera and audit frozen fixtures or live transfers.

Pass --stage saved --saved-run RUN to check previously recorded RGB without
rendering. The default renders a calibration sweep and drives four transfers.
Use a fresh output directory for each experiment. Reread it with --stage read.
"""

import argparse
import json
from contextlib import closing
from math import degrees, radians
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.cameras import cycles
from lab.core import Trial
from lab.experiment import picture
from lab.scale_transfer import Transfer, build, condition
from PIL import Image


def end_angles(rgb):
    """Fit the teal stripe and undo perspective around the horizontal pivot."""
    if rgb.shape != (512, 512, 3):
        raise ValueError("Expected the 512 by 512 end view")
    # The camera looks along -X. Camera right is world +Y, up is +Z.
    # Exclude the center of the image, where the deck's teal dots can appear,
    # and stay inside the stripe ends, clear of the fasteners and brushed rim.
    cols = np.flatnonzero((abs(np.arange(512) - 255.5) >= 18) & (abs(np.arange(512) - 255.5) < 60))
    red, green, blue = rgb[:, cols].astype(float).transpose(2, 0, 1)
    # Blue-gray metal has roughly equal steps in R, G and B. Use a
    # second difference to suppress the metal and retain antialiased teal.
    w = np.maximum(2 * green - red - blue - 4, 0)
    w[(green < 35) | (blue - red < 14)] = 0
    coarse = np.argmax(np.convolve(w.sum(1), np.ones(17), mode="same"))
    w[abs(np.arange(512) - coarse) > 11] = 0
    total = w.sum(0)
    good = total > 80
    if sum(good) < 68:
        raise ValueError("Too little of the teal stripe is visible")
    u = cols[good] - 255.5
    v = (255.5 - np.arange(512)) @ w[:, good] / total[good]
    slope, intercept = np.polyfit(u, v, 1)
    # The stripe is 300.30 mm from the pivot. Its center projects to
    # k = -L sin(pitch)/(D - L cos(pitch)), in focal-length units.
    length, distance = 300.30, 780.0
    focal = 256 / np.tan(np.deg2rad(13))
    k = intercept / focal
    pitch = np.arctan(k) - np.arcsin(k * distance / (length * np.hypot(1, k)))
    # Tilt changes the apparent slope, even with no camera yaw.
    roll = np.arctan(
        slope * (distance - length * np.cos(pitch)) / (distance * np.cos(pitch) - length)
    )
    return {
        "pitch_deg": float(np.rad2deg(pitch)),
        "roll_deg": float(np.rad2deg(roll)),
        "stripe_columns": int(good.sum()),
        "fit_rms_px": float(np.sqrt(np.mean((v - slope * u - intercept) ** 2))),
    }


GRID = [(p, r) for p in (-18, 0, 18) for r in (-5, -2, -0.75, -0.4, 0, 0.4, 0.75, 2, 5)]
GRID.extend([(-12.4, 1.65), (6.9, -2.1), (-1.5, 0.70), (1.5, -0.70)])


def frame(t, folder, stem, renderer):
    target = folder / f"{stem}-{renderer}.png"
    if renderer == "mujoco":
        target.write_bytes(picture(t, "end"))
    else:
        target.write_bytes(cycles(t, ["end"], samples=8)[0])
    pitch, roll = [degrees(t.data.joint(name).qpos[0]) for name in ("pivot", "roll")]
    record = {"file": target.name, "renderer": renderer, "pitch": float(pitch), "roll": float(roll)}
    with (folder / f"{stem}.jsonl").open("a") as out:
        out.write(json.dumps(record) + "\n")
    print(target.name, round(pitch, 4), round(roll, 4), flush=True)


def grid(folder, renderers):
    with closing(Trial(build(80, 3))) as t:
        for i, (p, r) in enumerate(GRID):
            stem = f"grid-{i:02}"
            (folder / f"{stem}.jsonl").write_text("")
            t.data.joint("pivot").qpos[0] = radians(p)
            t.data.joint("roll").qpos[0] = radians(r)
            mj.mj_forward(t.model, t.data)
            for renderer in renderers:
                frame(t, folder, stem, renderer)


def motions(folder, renderers, seeds):
    """Drive the example policy from public servo inputs, without optical feedback from the end."""
    from io import BytesIO

    from lab.ballast_bridge import sensor_readings
    from lab.experiment import sense, servo_observation
    from lab.pads import PadFeedback

    from examples.scale_transfer import Gimbal, Planar

    for seed in seeds:
        with closing(Trial(build(seed, 3))) as t:
            t.pads = PadFeedback(t.model, t.dt, moment_data=t.data)
            t.on_step = monitor = Transfer(t)
            actor = Planar() if condition(seed) == "planar" else Gimbal()
            for step in range(t.design.budget + 1):
                stem = f"live-{seed}-{step:02}"
                (folder / f"{stem}.jsonl").write_text("")
                for renderer in renderers:
                    if renderer == "cycles" and step not in (0, 5, 8, 18, 19, 20, 21):
                        continue
                    frame(t, folder, stem, renderer)
                if monitor.balanced:
                    break
                obs = sense(t)
                obs.pop("measurements")
                obs.update(servo_observation(t))
                obs.update(task="scale-transfer", prompt=t.design.prompt)
                if step == 0:
                    obs["rgb"] = np.asarray(Image.open(BytesIO(picture(t, "top"))))
                command = actor.act(sensor_readings(obs, precision=t.design.precision_load_cell))
                if command == "stop":
                    break
                t.act(command)
                monitor.wait_for_rest(t)
                if t.error:
                    raise RuntimeError(f"Trial {seed} step {step + 1} failed with {t.error}")
            if not monitor.balanced:
                raise RuntimeError(f"Trial {seed} did not balance")


def audit_run(run):
    """Check exact RGB bytes from a completed policy run before any image fitting."""
    import hashlib
    from io import BytesIO

    manifest = json.loads((run / "run.json").read_text())
    rows = []
    resets = {}
    for case in manifest["case_ids"]:
        folder = run / case
        record = json.loads((folder / "episode.json").read_text())
        if record["task"] != "scale-transfer" or record["seed"] < 80 or not record["camera_only"]:
            raise ValueError(f"{case} is not a camera-only Gimbal run")
        states = [record["initial"]] + [v["after"] for v in record["trajectory"]]
        for order, step in enumerate(record["calls"]):
            # A model decision can batch multiple joint commands.
            index = step.get("action_index", order)
            if len(step["image_sha256"]) != 3:
                raise ValueError(f"Expected three camera views for {case} at {index}")
            raw = (folder / f"observation-{index}-2.png").read_bytes()
            if hashlib.sha256(raw).hexdigest() != step["image_sha256"][2]:
                raise ValueError(f"End-view image failed hash check for {case} at {index}")
            rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
            values = end_angles(rgb)
            if not index:
                resets.setdefault((record["seed"] - 80) // 8, set()).add(
                    hashlib.sha256(rgb.tobytes()).hexdigest()
                )
            actual = states[index]["measurements"]
            rows.append(
                (
                    abs(values["pitch_deg"] - actual["angle_deg"]),
                    abs(values["roll_deg"] - actual["roll_deg"]),
                    values["stripe_columns"],
                    values["fit_rms_px"],
                )
            )
    return {
        "scope": "End camera from the recorded agent inputs. Verify each stored PNG against its image hash. Fit only its RGB, then compare with the logged state before that command.",
        "renderer": manifest["renderer"],
        "seeds": manifest["seeds"],
        "images": len(rows),
        "distinct_reset_rgbs_per_reference": [len(v) for v in resets.values()],
        "max_pitch_error_deg": round(max(r[0] for r in rows), 5),
        "max_roll_error_deg": round(max(r[1] for r in rows), 5),
        "min_stripe_columns": min(r[2] for r in rows),
        "max_stripe_fit_rms_px": round(max(r[3] for r in rows), 5),
    }


def measurements(folder, saved_run=None):
    """Compare decoded RGB with unrounded physical joint positions only after fitting."""
    results = []
    for stem in sorted(folder.glob("*.jsonl")):
        if not stem.name.startswith(("grid-", "live-")):
            continue
        for line in stem.read_text().splitlines():
            row = json.loads(line)
            values = end_angles(np.asarray(Image.open(folder / row["file"])))
            results.append(
                {
                    **row,
                    **values,
                    "pitch_error": abs(values["pitch_deg"] - row["pitch"]),
                    "roll_error": abs(values["roll_deg"] - row["roll"]),
                }
            )
    if not results:
        raise ValueError("No recorded end camera images")

    def summarize(rows):
        return {
            "images": len(rows),
            "min_stripe_columns": min(r["stripe_columns"] for r in rows),
            "max_pitch_error_deg": round(max(r["pitch_error"] for r in rows), 5),
            "max_roll_error_deg": round(max(r["roll_error"] for r in rows), 5),
            "max_stripe_fit_rms_px": round(max(r["fit_rms_px"] for r in rows), 5),
        }

    report = {
        "scope": "End-view optical check for the Panda Gimbal. Each renderer supplies 512 by 512 perspective RGB.",
        "method": "Fit a line through teal-weighted column centroids. Invert the pinhole projection of the 300.30 mm end face to obtain pitch from image height. Correct the slope for perspective to obtain signed roll. Compare both values with unrounded joints after fitting.",
        "camera": {
            "position_m": [0.78, 0.10, 0.18],
            "right": [0, 1, 0],
            "up": [0, 0, 1],
            "vertical_fov_deg": 26,
        },
        "grid": "Frozen kinematic fixtures span both pitch stops, level, both roll stops, the ±0.75 degree boundary, and four off-axis combinations. They do not model applied forces.",
        "motion": "Level 3 calibration transfers use the Gimbal or Planar example for the selected condition, with initial MuJoCo top RGB and servo feedback rounded by the public sensor_readings function. End images are withheld from the controller. MuJoCo samples every command boundary. Cycles uses 8 samples at reset and after commands 5, 8, 18, 19, 20 and 21.",
        "seeds": sorted(
            {int(r["file"].split("-")[1]) for r in results if r["file"].startswith("live-")}
        ),
        "limitations": "The reader requires the stated fixed camera. Subpixel motion and rounding affect readings close to the tolerance. A single image cannot verify speed, dwell time or contact.",
        "overall": summarize(results),
    }
    for prefix in ("grid", "live"):
        for renderer in ("mujoco", "cycles"):
            rows = [
                r
                for r in results
                if r["file"].startswith(prefix + "-") and r["renderer"] == renderer
            ]
            if rows:
                report[f"{prefix}_{renderer}"] = summarize(rows)
    if saved_run:
        report["saved_run"] = audit_run(saved_run)
    (folder / "measurements.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (folder / "optical-audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report["overall"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", choices=["mujoco", "cycles", "both"], default="both")
    parser.add_argument(
        "--stage", choices=["grid", "live", "both", "read", "saved"], default="both"
    )
    parser.add_argument("--saved-run", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[80, 82, 137, 143])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "saved":
        if not args.saved_run:
            parser.error("--stage saved requires --saved-run")
        payload = json.dumps(audit_run(args.saved_run), indent=2, allow_nan=False)
        (args.out / "saved-audit.json").write_text(payload + "\n")
        print(payload)
        raise SystemExit
    renderers = ["mujoco", "cycles"] if args.renderer == "both" else [args.renderer]
    if args.stage in ("grid", "both"):
        grid(args.out, renderers)
    if args.stage in ("live", "both"):
        motions(args.out, renderers, args.seeds)
    measurements(args.out, args.saved_run)
