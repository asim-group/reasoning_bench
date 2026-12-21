"""Replay two fixed visual controllers on the same recorded Pendulum Dock exposures.

python -m tools.check_dock_noise runs/continuous/pendulum-velocity-001 \
    --out runs/continuous/dock-noise/proof.json

This is a sensitivity test on display RGB. sRGB decoding approximates irradiance.
No RAW data, measured lens response or calibrated hardware noise is implied.
Only the three side images used by the controllers are read. No derived images
are saved. The optional CPU scorer applies direct joint commands in MuJoCo.
"""

import argparse
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    for lib in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[lib] = "1"

import numpy as np
from lab.dock_sensor import PROFILES, READ_E, sensor
from PIL import Image

from examples.pendulum_motion import Policy as Motion
from examples.pendulum_registered import Visual as Ruler

RANDOM_SEED = 4812
FRAMES = ((3, 1), (3, 2), (4, 1))  # probe, 40 ms earlier, brake


def read_episode(folder, seed):
    record = json.loads((folder / "episode.json").read_text())
    expected = {
        "task": "pendulum-dock",
        "level": 3,
        "seed": seed,
        "interface": "servo",
        "renderer": "mujoco",
        "motion_pair": True,
        "camera_only": True,
        "rgb": True,
        "step_ms": 2,
        "integration_ms": 0.5,
    }
    if any(record.get(k) != v for k, v in expected.items()) or len(record["trajectory"]) != 6:
        raise ValueError("Expected a six-command Pendulum Dock motion-pair episode")
    frames = []
    for step, index in FRAMES:
        call = record["calls"][step]
        raw = (folder / f"observation-{step}-{index}.png").read_bytes()
        if (
            call["side_history_ms"] != 40
            or call["image_sha256"][index] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("Exposure timing or PNG hash mismatch")
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode != "RGB" or im.size != (512, 512):
                raise ValueError("Expected native 512 px RGB")
            frames.append(np.asarray(im))
    return record, frames


def drive(actor, prompt, frames, recorded):
    """A later archived view is valid only after the exact preceding joint commands."""
    current, earlier, brake = frames
    actions = [actor.act({"prompt": prompt}), actor.act({}), actor.act({})]
    if actions != recorded[:3]:
        raise ValueError("The controller no longer executes the recorded probe")
    obs = {"rgb_side": current}
    if isinstance(actor, Motion):
        obs.update(rgb_side_earlier=earlier, side_history_ms=40)
    try:
        actions.append(actor.act(obs))
    except ValueError as exc:
        return None, {"status": "probe_rejected", "error": str(exc)}
    feature = actor.motion_px if isinstance(actor, Motion) else actor.lead_mm
    row = {"probe": round(feature, 5), "short": bool(actor.short)}
    if actor.short and actions != recorded[:4]:
        return None, {**row, "status": "brake_frame_unavailable"}
    try:
        actions.append(actor.act({"rgb_side": brake} if actor.short else {}))
    except ValueError as exc:
        return None, {**row, "status": "brake_rejected", "error": str(exc)}
    if actor.short:
        row["brake_mm"] = round(actor.brake_lead, 5)
    actions.append(actor.act({}))
    return actions, {**row, "status": "planned"}


def grade(record, actions):
    """Score only the returned servo vectors. The actor never receives the scene or seed."""
    from lab.experiment import run

    result = run("pendulum-dock", record["seed"], 3, interface="servo", actions=actions)
    if result["scene"] != record["scene"]:
        raise ValueError("Replay scene differs from the original recording")
    if actions == [step["action"] for step in record["trajectory"]]:
        for field in ("trajectory", "physics", "journey", "success"):
            if result[field] != record[field]:
                raise ValueError(f"Original action replay diverged in {field}")
    return {
        "success": result["success"],
        "hold_ms": result["journey"]["longest_hold_ms"],
        "reason": result["reason"],
    }


def summary(rows):
    def drift(key):
        values = [abs(r[key]) for r in rows if key in r]
        return {"n": len(values), "mean_abs": round(float(np.mean(values)), 5) if values else None}

    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "probe_drift": drift("probe_delta"),
        "brake_drift_mm": drift("brake_delta_mm"),
        "changed_plans": sum(r.get("changed", False) for r in rows),
        "graded": sum("success" in r for r in rows),
        "solved": sum(r.get("success", False) for r in rows),
    }


def audit(root, *, draws=3, score=True):
    if not 1 <= draws <= 20:
        raise ValueError("Choose 1 to 20 noise draws")
    rows = []
    sources = hashlib.sha256()
    replays = 0
    rng = np.random.default_rng(RANDOM_SEED)
    for seed in range(64, 72):
        record, frames = read_episode(root / f"pendulum-dock-{seed:04}", seed)
        for step, idx in FRAMES:
            sources.update(bytes.fromhex(record["calls"][step]["image_sha256"][idx]))
        recorded = [step["action"] for step in record["trajectory"]]
        baseline, cache = {}, {}
        for name, profile in PROFILES.items():
            for draw in range(draws if "white_e" in profile else 1):
                observed = [sensor(frame, rng, **profile) for frame in frames]
                for image in observed:
                    image.setflags(write=False)
                for controller, cls in (("motion", Motion), ("ruler", Ruler)):
                    actions, info = drive(cls(), record["prompt"], observed, recorded)
                    if name == "original":
                        if actions is None or (cls is Motion and actions != recorded):
                            raise ValueError("Clean baseline cannot reproduce the expected plan")
                        baseline[controller] = (actions, info)
                    reference, clean = baseline[controller]
                    row = dict(seed=seed, profile=name, draw=draw, controller=controller, **info)
                    for key, delta in (("probe", "probe_delta"), ("brake_mm", "brake_delta_mm")):
                        if key in row and key in clean:
                            row[delta] = round(row[key] - clean[key], 5)
                    if actions is not None:
                        row["changed"] = actions != reference
                        if score:
                            key = tuple(map(tuple, actions))
                            if key not in cache:
                                cache[key] = grade(record, actions)
                                replays += 1
                            row.update(cache[key])
                    rows.append(row)
    return {
        "scope": "Offline sensitivity on archived 512 px RGB. No hardware calibration.",
        "source_png_hashes_sha256": sources.hexdigest(),
        "numpy": np.__version__,
        "rng_seed": RANDOM_SEED,
        "draws_per_noisy_profile": draws,
        "sensor": "Assume sRGB, Gaussian lens PSF, 2x2 area sampling for half resolution, Poisson shot and Gaussian read noise, compensated gain and 8-bit sRGB.",
        "read_noise_e_rms": READ_E,
        "profiles": PROFILES,
        "probe_units": {"motion": "px over 40 ms", "ruler": "mm relative to wrist"},
        "scoring": "Only executable plans are graded. Unmatched brake views are unavailable. Drift compares valid estimates to each actor's own clean estimate.",
        "unique_joint_replays": replays,
        "summary": {
            name: {
                actor: summary(
                    [r for r in rows if r["profile"] == name and r["controller"] == actor]
                )
                for actor in ("motion", "ruler")
            }
            for name in PROFILES
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Recorded Pendulum Dock motion-pair episodes 64–71")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--no-physics", action="store_true", help="Compare optical decisions only")
    args = parser.parse_args()
    report = audit(args.root, draws=args.draws, score=not args.no_physics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], allow_nan=False))


if __name__ == "__main__":
    main()
