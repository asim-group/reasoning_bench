"""Reproduce Four Marbles stops, rounded warnings and separate fixed-target holds.

    python -m tools.check_tray_limits --steps-us 1000 500 250 --out runs/tray-limits.json

Retrospective analysis of recorded increments. The warning uses only public
measurements and the requested action. The offline comparison also sees
forces and trajectory. No renderer, policy, network request or score changes.
"""

import argparse
import hashlib
import json
from collections import deque
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles.servo import FourServoTrial

from reasoning_bench import robot_tools
from reasoning_bench.protocol import FOUR_MARBLES
from reasoning_bench.report import read_run
from tools.check_turnstile import packet

AGENT = "four-stagger-astra-001"
CONTROL = "four-stagger-sky-unwedge-001"


def projected(measurements, action):
    """Independent first-order check using the exact same public sensor bins as the agent."""
    robot = measurements["robot"]
    delta = np.asarray(action[2:]).reshape(2, 5)
    change = np.einsum("ijk,ik->ij", robot["pad_jacobian"], delta)
    z = 1000 * measurements["proprio"][2]
    dz = change[:, 2].mean()
    peak = np.linalg.norm(np.asarray(robot["handle_wrenches"])[:, 3:], axis=1).max()
    # Subtract pad separation times common yaw to isolate differential shear.
    shear = change[0, 1] - change[1, 1] - 290 * change[:, 5].mean()
    reason = None
    if measurements["grasped"]:
        if z + dz > 72:
            reason = "height"
        elif peak >= 0.75 * 0.18:
            reason = "moment"
    values = {"next_z_mm": round(float(z + dz), 3), "peak_nm": round(float(peak), 5)}
    expected = {"reason": reason, **values} if reason else None
    if robot_tools.servo_warning(measurements, action) != expected:
        raise ValueError("Monitor disagrees with public-packet calculation")
    return {
        "reason": reason,
        **values,
        "z_mm": round(float(z), 3),
        "pad_shear_mm": round(float(shear), 5),
    }


class Probe(FourServoTrial):
    """Keep 1 kHz target interpolation and grading while refining the solver."""

    def prepare(self, dt_us):
        self.substeps = 1000 // dt_us
        self.model.opt.timestep = dt_us / 1e6
        self.wrenches = np.zeros((10 * self.substeps, 2, 6))
        self.recent = deque(maxlen=50 * self.substeps)
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.force = np.empty(6)
        self.reset_peaks()

    def reset_peaks(self):
        self.max_z = self.max_torque = 0.0

    def _integrate(self):
        for _ in range(self.substeps):
            super()._integrate()
            d = self.data
            z = float(d.qpos[2] * 1000)
            moments = np.linalg.norm(self.wrenches[self.wrench_cursor - 1, :, 3:], axis=1)
            self.max_z = max(self.max_z, z)
            self.max_torque = max(self.max_torque, float(moments.max()))
            pairs = []
            for index, c in enumerate(d.contact):
                mj.mj_contactForce(self.model, d, index, self.force)
                pairs.append((self.names[c.geom1], self.names[c.geom2], float(self.force[0])))
            self.recent.append((d.time, z, moments, pairs))

    def readings(self, estimate):
        obs = packet(self)
        obs["robot"]["name"] = self.robot
        obs.update(
            task=FOUR_MARBLES,
            track="servo",
            step=self.steps,
            camera=self.camera,
            remaining=self.step_limit - self.steps,
            time_ms=round(self.data.time * 1000),
        )
        return robot_tools.describe(obs, tray_estimate=estimate)

    def peaks(self):
        return {"max_z_mm": round(self.max_z, 6), "max_moment_nm": round(self.max_torque, 7)}

    def end_window(self):
        """Read continuous endpoint and corresponding 10 ms averaged, rounded wrist sample."""
        _, z, moments, pairs = self.recent[-1]
        # Sample backwards from the last solve so the final crossing is always included.
        marks = list(reversed(self.recent))[:: 5 * self.substeps][:7][::-1]
        bins = self.readings(False)
        measured = np.asarray(bins["robot"]["handle_wrenches"])[:, 3:]
        return {
            "actual_z_mm": round(z, 6),
            "vertical_mm_s": round(float(self.data.qvel[2] * 1000), 4),
            "observed_z_mm": round(1000 * bins["proprio"][2], 4),
            "actual_moments_nm": moments.round(7).tolist(),
            "observed_moments_nm": np.linalg.norm(measured, axis=1).round(7).tolist(),
            "wrenches_n_nm": self.wrenches[self.wrench_cursor - 1].round(7).tolist(),
            "contacts_n": [[a, b, round(f, 6)] for a, b, f in pairs],
            "max_contact_n_last_50ms": round(
                max((f for *_, cs in self.recent for _, _, f in cs), default=0), 6
            ),
            "samples_ms_z_mm_peak_nm": [
                [round(ms * 1000, 3), round(height, 6), round(float(torques.max()), 7)]
                for ms, height, torques, _ in marks
            ],
        }


def start(meta, case, row, dt_us):
    trial = Probe(
        case.layout,
        arm=meta["arm"],
        camera=meta["camera"],
        wrist_sensors=True,
        union_deck=True,
        pattern=case.paired_ball,
    )
    trial.robot = meta["robot"]
    if trial.scene_hash != row["scene_sha256"]:
        trial.close()
        raise ValueError("Unexpected scene hash")
    trial.prepare(dt_us)
    return trial


def coast(meta, case, row, dt_us, warning):
    """Replay the recorded prefix from reset, then hold targets for five ticks."""
    with closing(start(meta, case, row, dt_us)) as t:
        for action in row["actions"][: warning["step"]]:
            t.step(action)
        reading = t.readings(False)
        if projected(reading, row["actions"][t.steps])["reason"] != warning["reason"]:
            raise ValueError("Warning did not reproduce on the control prefix")
        t.reset_peaks()
        for _ in range(5):
            t.step([0] * 12)
            if t.done:
                break
        return {
            "duration_ms": round(t.data.time * 1000 - 50 * warning["step"]),
            "outcome": t.reason or "hold_complete",
            **t.peaks(),
        }


def replay(meta, case, row, calls, dt_us):
    requests = {c["step"]: c for c in calls if c["episode"] == case.id}
    estimate = meta.get("tray_estimate", False)
    with closing(start(meta, case, row, dt_us)) as t:
        timeline = []
        last_request = None
        for ix, action in enumerate(row["actions"]):
            before = t.readings(estimate)
            if ix in requests:
                last_request = requests[ix]
                if dt_us == 1000 and last_request["request"]["measurements"] != before:
                    raise ValueError(f"{case.id} tick {ix} disagrees with the logged measurement")
            values = projected(before, action)
            timeline.append({"step": ix, "model_request": ix in requests, **values})
            t.step(action)
            if (
                dt_us == 1000
                and last_request
                and t.steps == last_request["step"] + last_request["executed"]
                and t.readings(estimate) != last_request["after"]
            ):
                raise ValueError(f"{case.id} tick {ix} disagrees with logged feedback")
            if t.done:
                break
        if dt_us == 1000 and any(row[k] != v for k, v in t.result().items()):
            raise ValueError(f"Different nominal result for {case.id}")
        if t.data.warning.number.any() or not np.isfinite(t.data.qpos).all():
            raise ValueError("Invalid dynamics")
        warnings = [x for x in timeline if x["reason"]]
        output = {
            "episode": case.id,
            "dt_us": dt_us,
            "recorded_outcome": row["reason"],
            "outcome": t.reason or "commands_exhausted",
            "ticks": t.steps,
            "end_ms": round(1000 * t.data.time),
            "seated": sum(t.occupied()),
            "warnings": warnings,
            "nonwarning_max_next_z_mm": max(
                (x["next_z_mm"] for x in timeline if not x["reason"]), default=None
            ),
            "nonwarning_max_public_moment_nm": max(
                (x["peak_nm"] for x in timeline if not x["reason"]), default=None
            ),
            **t.peaks(),
            "end_window": t.end_window(),
        }
        if last_request:
            output["last_call"] = {
                "call": last_request["call"],
                "requested": last_request["arguments"]["ticks"],
                "pre_action_samples": timeline[last_request["step"] :],
            }
    if warnings:
        output["first_warning_lead_ms"] = output["end_ms"] - 50 * warnings[0]["step"]
        output["separate_hold"] = coast(meta, case, row, dt_us, warnings[0])
    return output


def audit(trials, steps=(1000, 500)):
    if not steps or steps[0] != 1000 or not set(steps) <= {1000, 500, 250}:
        raise ValueError("Begin with nominal 1000 us, then optionally 500 and 250")
    reports = {}
    reference = None
    for name in (AGENT, CONTROL):
        path = trials / name
        meta, rows, cases = read_run(path)
        if not (
            meta["task"] == FOUR_MARBLES
            and meta["track"] == "servo"
            and meta["camera_only"]
            and meta["wrist_sensors"]
            and meta["union_deck"]
            and meta["ball"] == "paired"
        ):
            raise ValueError("Expected paired Four Marbles with wrist sensors")
        scenes = {r["id"]: r["scene_sha256"] for r in rows}
        if reference is not None and scenes != reference:
            raise ValueError("Control must use the same cases and scenes")
        reference = scenes
        calls = []
        if name == AGENT:
            source = (path / "decisions.jsonl").read_text().splitlines()
            calls = [e for e in map(json.loads, source) if e["status"] == "motion"]
        reports[name] = {
            "episodes_sha256": hashlib.sha256((path / "episodes.jsonl").read_bytes()).hexdigest(),
            "runs": [
                replay(meta, case, row, calls, dt)
                for dt in steps
                for case, row in zip(cases, rows, strict=True)
            ],
        }
    return {
        "scope": "Post hoc warning check on frozen public actions. The original sensor packets and results are verified at 1000 us. Finer steps replay the same increments without new observations to the controller.",
        "warning": "Before each 50 ms tick while grasped, height estimate above 72 mm using public pad Jacobians or largest rounded wrist moment magnitude at least 0.135 N m. No claim of safety on unseen commands.",
        "control": "A separate fresh run holds joint targets for 250 ms from the first flagged tick. No scoring change or corrective motion.",
        "timing": "Zero-based ticks. Forces come from the solve that produced each sample. Reactions are compared to the last 10 ms vector average with sensor rounding.",
        "mujoco": mj.__version__,
        "reports": reports,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps-us", type=int, nargs="+", default=[1000, 500])
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.trials, args.steps_us)
    with args.out.open("x") as stream:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=stream)
