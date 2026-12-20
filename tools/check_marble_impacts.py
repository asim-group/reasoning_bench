"""Audit rail impacts and SO-101 tracking in archived precision Maze actions.

Run python -m tools.check_marble_impacts --out runs/impacts.json to replay
frozen commands. Run again with --feedback and a new path for the local
visual controller, with OpenGL available. Both keep the 1 kHz arm controller
and 20 Hz action cadence unchanged. Neither requires model credentials.
"""

import argparse
import json
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from marble_maze import bimanual, scene
from marble_maze.control import LIFT, MarbleTrial, handles
from marble_maze.layout import PITCH, pair, solve
from marble_maze.rails import disjoint

from reasoning_bench.native import path_for
from reasoning_bench.protocol import MARBLE, TASKS, observation
from reasoning_bench.robots import select_robot

ASTRA = "marble-camera-astra-001"
VISION = "marble-camera-simple"


def partition(layout, occlusion):
    """Keep the original deck, slot widths, visuals, mass and inertia."""
    root = ET.fromstring(scene.xml(layout, occlusion=occlusion))
    tray = root.find(".//body[@name='carriage']")
    for g in tray.findall("geom"):
        if g.get("name", "").startswith(("wall_", "slot_")):
            g.attrib.update(contype="0", conaffinity="0")
    for i, (p, h) in enumerate(disjoint(scene.walls(layout.edges), scene.slot_walls(layout.slots))):
        ET.SubElement(
            tray,
            "geom",
            type="box",
            name=f"rail_{i}",
            group="5",
            rgba="0 0 0 0",
            pos=scene._vec(p),
            size=scene._vec(h),
            mass="0",
            contype="1",
            conaffinity="2",
        )
    return ET.tostring(root, encoding="unicode")


class Separate(MarbleTrial):
    _scene = staticmethod(partial(bimanual.scene, build_xml=partition))


class Audit:
    def __init__(self, t, parts):
        self.t, self.parts = t, parts
        m = t.model
        self.dt = m.opt.timestep / parts
        self.advance = mj.mj_step
        self.servo = t.drive.loaded_command
        self.axes = t.drive.velocities
        self.hinges = m.jnt_qposadr[m.jnt_limited]
        self.low, self.high = m.jnt_range[m.jnt_limited].T
        self.marble = m.geom("marble").id
        self.mass = m.body("ball").mass[0]
        self.peak = self.speed = self.moment = self.compensated = self.over = 0.0
        self.rail_impulse = self.penetration = self.v_in = self.slope = 0.0
        self.events = self.duplicates = 0
        self.last = -1.0
        self.first = None
        self.path = []
        self.command_clock = m.opt.timestep
        m.opt.timestep = self.dt

    def loaded(self, data, target):
        # The arm's integral filter and velocity prediction use the servo
        # period. In the refinement, hold each command over two physics steps.
        data.model.opt.timestep = self.command_clock
        try:
            return self.servo(data, target)
        finally:
            data.model.opt.timestep = self.dt

    def step(self, m, d):
        for _ in range(self.parts):
            self.advance(m, d)
            # Sample forces from the actual integration, before mj_forward
            # evaluates a new constraint system at the end of the millisecond.
            torque = d.qfrc_actuator[self.axes]
            self.speed = max(self.speed, abs(d.qvel[self.axes]).max())
            self.moment = max(self.moment, abs(torque).max())
            self.compensated = max(self.compensated, abs(torque + d.qfrc_gravcomp[self.axes]).max())
            q = d.qpos[self.hinges]
            self.over = max(self.over, (self.low - q).max(), (q - self.high).max())
            self.slope = max(self.slope, 1 - d.xmat[self.t.board, 8])
            if d.ncon:
                self.contacts(d)

    def contacts(self, d):
        # Elliptic friction stores the relative normal velocity as the first
        # constraint row, including the instantaneous motion of both bodies.
        total = speed = 0.0
        points = set()
        duplicate = False
        for c in d.contact:
            if self.marble not in c.geom or self.t.deck.intersection(c.geom):
                continue
            j = c.efc_address
            if j < 0 or d.efc_force[j] <= 0:
                continue
            total += d.efc_force[j]
            speed = max(speed, -d.efc_vel[j])
            self.penetration = max(self.penetration, -c.dist)
            point = tuple(c.pos.round(8))
            duplicate |= point in points
            points.add(point)
        if not total:
            return
        self.duplicates += int(duplicate)
        self.peak = max(self.peak, total)
        self.rail_impulse += self.dt * total
        self.v_in = max(self.v_in, speed)
        if speed >= 0.1:
            if d.time - self.last > 0.01:
                self.events += 1
            self.last = d.time
        if self.first is None:
            self.first = [round(float(v), 5) for v in (d.time - self.dt, speed, total)]

    def record(self, actions):
        t = self.t
        with (
            patch.object(mj, "mj_step", self.step),
            patch.object(t.drive, "loaded_command", self.loaded),
        ):
            for a in actions:
                if t.done:
                    break
                t.step(a)
                cell = np.floor(t.local[:2] / PITCH + 3).astype(int).tolist()
                if not self.path or cell != self.path[-1]:
                    self.path.append(cell)
        if (
            t.data.warning.number.any()
            or t.reason == "invalid_physics"
            or t.data.qfrc_applied.any()
            or t.data.xfrc_applied.any()
        ):
            raise ValueError("Invalid trial dynamics")
        peaks = {
            "peak_axis_rad_s": self.speed,
            "peak_motor_nm": self.moment,
            "peak_motor_plus_gravity_compensation_nm": self.compensated,
            "joint_overtravel_rad": self.over,
            "max_slope_deg": np.degrees(np.arccos(1 - self.slope)),
            "peak_incoming_mm_s": self.v_in * 1000,
            "normal_energy_uj": 0.5 * self.mass * self.v_in**2 * 1e6,
            "peak_rail_n": self.peak,
            "rail_impulse_mns": self.rail_impulse * 1000,
            "rail_penetration_mm": self.penetration * 1000,
        }
        return {
            "integration_ms": self.dt * 1000,
            "outcome": t.result()["reason"],
            "steps": t.steps,
            "goal_error_mm": t.result()["goal_error_mm"],
            "cell_changes_20hz": len(self.path) - 1,
            "fast_impacts": self.events,
            "coincident_samples": self.duplicates,
            "first_rail": self.first,
            **{k: round(float(v), 6) for k, v in peaks.items()},
        }


def audit(e, arm, *, separate, parts, stress=False):
    layout = pair(0, maze="precision")["AB".index(e["variant"])]
    trial = Separate if separate else MarbleTrial
    with closing(trial(layout, arm=arm, occlusion="simple", camera_only=True)) as t:
        row = Audit(t, parts).record(e["actions"])
        if not separate and parts == 1 and not stress:
            for field, value in t.result().items():
                if e[field] != value:
                    raise ValueError(f"{e['id']}: archive mismatch in {field}")
    return {"id": e["id"], "disjoint": separate, "shortest_path": len(solve(layout)) - 1, **row}


def feedback(t):
    """Request a fresh public camera observation before every action."""
    from examples.see_marble import Policy

    controller = Policy()
    t.robot = "urdf"
    while not t.done:
        obs = observation(
            t,
            "continuous",
            TASKS[MARBLE].prompt,
            t.steps,
            None,
            True,
            task=MARBLE,
            camera_only=True,
        )
        if "marble" in obs or obs["time_ms"] != 50 * t.steps:
            raise ValueError("Unexpected camera feedback")
        action = controller.act(obs)
        if isinstance(action, str) and action == "stop":
            break
        yield action


def visual_control(arm):
    from marble_maze.runoff import runoff_pair

    digests = []
    for layout in runoff_pair(0):
        with closing(MarbleTrial(layout, arm=arm, occlusion="hard", camera_only=True)) as t:
            digests.append(sha256(t.image().tobytes()).hexdigest())
    rows = []
    for cls in (MarbleTrial, Separate):
        for variant, layout in zip("AB", pair(0, maze="precision"), strict=True):
            with closing(cls(layout, arm=arm, occlusion="simple", camera_only=True)) as t:
                row = Audit(t, 2).record(feedback(t))
            rows.append({"variant": variant, "disjoint": cls is Separate, **row})
            print(variant, cls.__name__, row["outcome"], row["steps"], flush=True)
    return {
        "scope": "Precision 0A/B with simple covers and examples.see_marble.Policy. Fresh public RGB at 20 Hz. Servo at 1 kHz. Integration at 2 kHz. Separate runoff 0A/B reset image comparison under hard covers. No new scores.",
        "mujoco": mj.__version__,
        "hard_runoff_reset_rgb_sha256": digests,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--feedback", action="store_true", help="Run the calibrated vision baseline at half step"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    _, arm = select_robot("so101", task=MARBLE)
    if args.feedback:
        result = visual_control(arm)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            print(json.dumps(result, indent=2, allow_nan=False), file=f)
        return
    root = ET.parse(path_for("so101"))
    names = [j["name"] for j in arm["joints"] if j["type"] != "fixed"]
    limits = [root.find(f"./joint[@name='{name}']/limit") for name in names]
    rows = []
    sources = {}
    for tag in (ASTRA, VISION):
        raw = (args.trials / tag / "episodes.jsonl").read_bytes()
        sources[tag] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            e = json.loads(line)
            if e["seed"] != 0:
                continue
            for separate in (False, True):
                for parts in (1, 2):
                    row = audit(e, arm, separate=separate, parts=parts)
                    rows.append({"source": tag, **row})
                    print(
                        tag,
                        e["id"],
                        separate,
                        parts,
                        row["outcome"],
                        row["fast_impacts"],
                        flush=True,
                    )
            if tag == ASTRA and e["variant"] == "A":
                # A physically available extreme command, with the original pickup.
                a = e["actions"][:36]
                for sign in [1, -1] * 6:
                    angle = np.radians(8 * sign)
                    a.extend([handles(LIFT, angle, angle)] * 8)
                for parts in (1, 2):
                    row = audit({**e, "actions": a}, arm, separate=True, parts=parts, stress=True)
                    rows.append({"source": "alternating_diagonal", **row})
    report = {
        "scope": "Two-arm SO-101 precision 0A/B. Fixed commands, no new scores. Controller remains at 1 kHz. Only the time step and rail partition vary. No policy sees new frames. Stopped means the frozen stream ended without a terminal result.",
        "archives_sha256": sources,
        "mujoco": mj.__version__,
        "alternating_diagonal": "0A pickup then 12 alternating simultaneous ±8 degree roll and pitch requests, 400 ms each.",
        "limits": "Minimum URDF values across powered axes. Motor plus ideal gravity compensation is the summed generalized effort. This does not validate physical motors or the grip.",
        "min_axis_speed_limit_rad_s": min(float(g.get("velocity")) for g in limits),
        "min_axis_effort_limit_nm": min(float(g.get("effort")) for g in limits),
        "fast_impacts": "Diagnostic count of relative normal approaches ≥100 mm/s, separated by >10 ms. Repeated and simultaneous samples are grouped. Not a safety threshold.",
        "coincident_samples": "Integration steps with loaded contacts at the same rail point to 10 nm.",
        "first_rail": "Time in s, approach speed in m/s, summed normal force in N. Rail force and impulse sum contacts per integration step, excluding the deck. Energy uses peak normal speed and the marble mass.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).removesuffix("\n}"))
        f.write(',\n  "runs": [\n    ')
        f.write(",\n    ".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in rows))
        f.write("\n  ]\n}\n")


if __name__ == "__main__":
    main()
