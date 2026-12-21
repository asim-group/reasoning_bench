"""Audit the passive Pendulum Dock and frozen Panda trajectories.

Run python -m tools.check_pendulum --out runs/pendulum.json.
The small-angle test fixes the cart in an isolated copy of the scene. The
free-motion test keeps the original rail and checks energy including its
translation and coupling to the pendulum. Only the joint replays are scored.
"""

import argparse
import hashlib
import json
from collections import deque
from contextlib import closing
from copy import copy
from dataclasses import replace
from math import cos, degrees, pi, radians, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from lab import pendulum_dock as dock
from lab.core import Trial
from lab.experiment import joint_library, run

TASK = "pendulum-dock"
STEPS = (0.002, 0.001)
SLIDE = "travel"
HINGE = "swing"


def pivot(model, data):
    """Project the actual principal inertias onto the world pivot and shift by m l²."""
    j = model.joint(HINGE)
    b = int(j.bodyid[0])
    axis = data.xaxis[j.id]
    lever = data.xipos[b] - data.xanchor[j.id]
    radius = np.cross(axis, lever)
    distance = float(np.linalg.norm(radius))
    mass = float(model.body_mass[b])
    if not (
        np.allclose(abs(axis), (0, 1, 0))
        and np.allclose(lever[2], -distance)
        and np.isclose(mass, model.body_subtreemass[b])
        and np.allclose(model.opt.gravity, [0, 0, -9.81])
        and not j.stiffness[0]
    ):
        raise ValueError("Expected one rigid mass hanging below a horizontal pivot")
    principal = axis @ data.ximat[b].reshape(3, 3)
    central = float(model.body_inertia[b] @ (principal**2))
    dof = j.dofadr[0]
    inertia = central + mass * distance**2 + float(model.dof_armature[dof])
    k = mass * distance * -float(model.opt.gravity[2])
    damping = float(model.dof_damping[dof])
    frequency = sqrt(k / inertia - (damping / (2 * inertia)) ** 2)
    return {
        "mass_kg": mass,
        "length_m": distance,
        "pivot_kg_m2": inertia,
        "gravity_nm": k,
        "coupling_kg_m": float(mass * radius[0]),
        "damping_nms": damping,
        "linear_period_s": 2 * pi / frequency,
    }


def _ring_design(design, condition):
    # Removing the prismatic joint fixes the parent mechanically. No position
    # or velocity is prescribed during integration. The free copy retains it.
    world = design.world
    if condition not in ("parked", "gliding", "native"):
        raise ValueError("Unknown cart condition")
    if condition != "native":
        root = ET.fromstring(f"<root>{world}</root>")
        (parent,) = root.findall(f".//joint[@name='{SLIDE}']/..")
        slider = parent.find(f"joint[@name='{SLIDE}']")
        if condition == "parked":
            parent.remove(slider)
            # Once welded to world, MuJoCo no longer filters parent-child
            # collisions. Restore the native bearing's self-collision exclusion.
            parent.find("geom[@name='axle']").attrib.update(contype="0", conaffinity="0")
        else:
            slider.attrib.update(damping="0", frictionloss="0")
        world = "".join(ET.tostring(child, encoding="unicode") for child in root)
    return replace(
        design,
        world=world,
        observe=lambda data: {},
        grade=lambda data: False,
        contact_rule=None,
        failure=None,
    )


def ring(design, dt, *, condition):
    """Compare same-direction crossings and mechanical energy from a 2° release."""
    parked = condition == "parked"
    with closing(Trial(_ring_design(design, condition), dt=dt)) as trial:
        m, d = trial.model, trial.data
        spec = pivot(m, d)
        hinge = d.joint(HINGE)
        inertia = spec["pivot_kg_m2"]
        k = spec["gravity_nm"]
        coupling = spec["coupling_kg_m"]
        total = 0.0
        dofs = [m.joint(HINGE).dofadr[0]]
        if not parked:
            slide = m.joint(SLIDE)
            if not np.allclose(d.xaxis[slide.id], [1, 0, 0]) or slide.stiffness[0]:
                raise ValueError("Expected a passive horizontal slide")
            total = m.body_subtreemass[slide.bodyid[0]] + m.dof_armature[slide.dofadr[0]]
            dofs.append(slide.dofadr[0])
        if condition == "gliding":
            # With no external X force, total momentum is zero. Eliminating
            # cart velocity gives the reduced small-angle inertia J-C²/M.
            inertia_eff = inertia - coupling**2 / total
            spec["linear_period_s"] = float(
                2 * pi / sqrt(k / inertia_eff - (spec["damping_nms"] / (2 * inertia_eff)) ** 2)
            )
        if m.dof_frictionloss[dofs[0]]:
            raise ValueError("Linear period assumes a viscous hinge without dry friction")
        hinge.qpos[0] = radians(2)
        mj.mj_forward(m, d)

        def energy(theta, speed):
            omega = speed[0]
            vx = 0.0 if parked else speed[1]
            return (
                0.5 * (inertia * omega**2 + total * vx**2)
                + coupling * cos(theta) * omega * vx
                + k * (1 - cos(theta))
            )

        angle = float(hinge.qpos[0])
        speed = d.qvel[dofs]
        initial = energy(angle, speed)
        dissipated = defect = travel = momentum = 0.0
        crossings = []
        start = d.time
        damping = m.dof_damping[dofs]
        for _ in range(round(3.75 * spec["linear_period_s"] / trial.dt)):
            trial._step()
            if trial.error or trial.external or d.ncon:
                raise ValueError("Unexpected contact or invalid isolated dynamics")
            theta = float(hinge.qpos[0])
            rates = d.qvel[dofs]
            mean = (speed + rates) / 2
            # Include the rail solver's dry-friction work. With no contact or
            # engaged stop it is the only possible constraint on the slide.
            dissipated += trial.dt * ((damping * mean - d.qfrc_constraint[dofs]) @ mean)
            value = energy(theta, rates)
            defect = max(defect, abs(value + dissipated - initial) / initial)
            if not parked:
                travel = max(travel, abs(float(d.joint(SLIDE).qpos[0])))
                momentum = max(momentum, abs(total * rates[1] + coupling * cos(theta) * rates[0]))
            if angle > 0 >= theta:
                crossings.append(d.time - start - trial.dt + trial.dt * angle / (angle - theta))
            angle, speed = theta, rates
        if len(crossings) < 3:
            raise ValueError("Too few crossings for a period estimate")
        period = float(np.mean(np.diff(crossings)))
        return {
            "integration_ms": trial.dt * 1000,
            "period_ms": round(period * 1000, 6),
            "initial_uj": round(float(initial * 1e6), 6),
            "remaining_uj": round(float(value * 1e6), 6),
            "lost_uj": round(float(dissipated * 1e6), 6),
            "max_energy_defect_fraction": round(float(defect), 8),
            "max_travel_mm": round(travel * 1000, 6),
            "condition": condition,
            **(
                {
                    "period_error_fraction": round(period / spec["linear_period_s"] - 1, 8),
                    "linear_period_ms": round(spec["linear_period_s"] * 1000, 6),
                }
                if condition != "native"
                else {}
            ),
            **(
                {"peak_net_momentum_kg_m_s": round(float(momentum), 10)}
                if condition == "gliding"
                else {}
            ),
        }


def idle(design, dt, *, level=3):
    """Wait longer than every docking deadline before any motion."""
    with closing(Trial(design, dt=dt)) as trial:
        spec = pivot(trial.model, trial.data)
        trial.on_step = journey = dock.Journey(trial, level, None)
        trial._settle(5.0)
        return {
            "integration_ms": trial.dt * 1000,
            "elapsed_ms": round(trial.data.time * 1000, 5),
            "reason": trial.error,
            "contacts": trial.contacts,
            "timer_started": journey.start is not None,
            "travel_mm": round(float(trial.data.joint(SLIDE).qpos[0] * 1000), 9),
            "swing_deg": round(degrees(trial.data.joint(HINGE).qpos[0]), 9),
            "pivot": spec,
        }


def clearance(design):
    """Unscored forward-kinematics scan with stationary gripper and physical rails."""
    with closing(Trial(design)) as t:
        m, d = t.model, t.data
        hits = 0
        angles = range(-90, 91, 3)
        xs = np.linspace(-167.95, 167.95, 67)
        for x in xs:
            d.joint(SLIDE).qpos[0] = (x - dock.START_X) / 1000
            for angle in angles:
                d.joint(HINGE).qpos[0] = radians(angle)
                mj.mj_forward(m, d)
                hits += int(d.ncon > 0)
        limits = []
        d.joint(HINGE).qpos[0] = 0
        for sign in (-1, 1):
            d.joint(SLIDE).qpos[0] = (sign * 168.05 - dock.START_X) / 1000
            mj.mj_forward(m, d)
            pairs = {tuple(sorted(m.geom(i).name for i in c.geom)) for c in d.contact}
            if pairs != {("carriage", f"post_{sign * 204}")}:
                raise ValueError(f"Unexpected stop contact {pairs}")
            limits.append(round(float(-1000 * min(d.contact.dist)), 6))
        return {
            "poses": len(xs) * len(angles),
            "contact_poses": hits,
            "post_penetration_at_x_plus_minus_168_05_mm": limits,
        }


def reference(seed, level):
    design = dock.build(TASK, seed, level)
    with closing(Trial(design)) as t:
        library = joint_library(t, privileged=True)
        return [v for skill in design.reference for v in library[skill]]


class Motion:
    """Collect substep extremes without supplying any motion to the task."""

    def __init__(self, target):
        self.target = target

    def begin(self, slug, index, trial):
        self.history = deque(maxlen=round(0.25 / trial.dt))
        self.rail = trial.data.joint(SLIDE)
        self.hinge = trial.data.joint(HINGE)
        self.swing = trial.data.joint(HINGE).qpos
        self.last = self.peak = 0.0
        self.pendulum_hits = 0
        self.first_departure = None
        self.bob = trial.model.body("pendulum").id
        self.details = {}

    def action(self, index, command):
        pass

    def frame(self, trial):
        pass

    def step(self, t):
        triggered = (
            t.force > 0.1
            if t.design.sensor_profile == "dock-contact-v1"
            else abs(self.rail.qpos[0]) >= 0.0005
        )
        if self.first_departure is None and triggered:
            self.first_departure = t.ticks
        self.history.append(
            (
                abs(dock.START_X + 1000 * self.rail.qpos[0] - self.target),
                1000 * abs(self.rail.qvel[0]),
                abs(degrees(self.swing[0])),
                abs(self.hinge.qvel[0]),
                1000 * t.data.qpos[-2:].sum(),
                t.force,
            )
        )
        self.peak = max(self.peak, abs(self.swing[0]))
        if t.force >= 0.05:
            self.last = t.data.time
        if t.data.ncon and self.bob in t.model.geom_bodyid[t.data.contact.geom]:
            self.pendulum_hits += 1

    def end(self, t, result):
        d = t.data
        elapsed = (
            None
            if self.first_departure is None
            else round((t.ticks - self.first_departure) * t.dt * 1000, 3)
        )
        if elapsed != result["journey"]["elapsed_ms"]:
            raise ValueError("Inconsistent departure time")
        self.details = {
            "peak_angle_deg": round(degrees(self.peak), 4),
            "final_angle_deg": round(degrees(self.swing[0]), 5),
            "final_rate_deg_s": round(degrees(d.joint(HINGE).qvel[0]), 5),
            "final_travel_mm": round(float(1000 * d.joint(SLIDE).qpos[0]), 6),
            "final_speed_mm_s": round(float(1000 * d.joint(SLIDE).qvel[0]), 6),
            "final_tip_mm": round(float(t.arm.tip(d)[2] * 1000), 3),
            "no_hand_force_ms": round((d.time - self.last) * 1000, 4),
            "pendulum_contact_ms": round(self.pendulum_hits * t.dt * 1000, 4),
        }
        if not result["success"]:
            return
        window = np.array(self.history)
        self.details["last_250ms"] = {
            "duration_ms": round(len(window) * t.dt * 1000),
            "peak_error_mm": round(float(window[:, 0].max()), 5),
            "peak_speed_mm_s": round(float(window[:, 1].max()), 5),
            "peak_angle_deg": round(float(window[:, 2].max()), 5),
            "peak_rate_rad_s": round(float(window[:, 3].max()), 6),
            "min_aperture_mm": round(float(window[:, 4].min()), 5),
            "peak_hand_force_n": round(float(window[:, 5].max()), 5),
        }
        # The scored trial has ended. Coast a separate copy for one second,
        # without the deadline, to expose residual oscillation or late creep.
        coast = copy(d)
        x = coast.joint(SLIDE).qpos
        start = float(x[0])
        angle = coast.joint(HINGE).qpos
        peak = drift = 0.0
        for _ in range(round(1 / t.dt)):
            t.arm.drive(coast)
            mj.mj_step(t.model, coast)
            if coast.ncon or coast.warning.number.any():
                raise ValueError("Unexpected contact or instability during coast")
            peak = max(peak, abs(angle[0]))
            drift = max(drift, abs(x[0] - start))
        self.details.update(
            coast_peak_deg=round(degrees(peak), 5),
            coast_max_drift_mm=round(float(drift * 1000), 6),
        )


def measure(seed, level, source, commands, dt):
    target = dock.layout(seed, level)[0]
    motion = Motion(target)
    row = run(
        TASK,
        seed,
        level,
        dt=dt,
        actions=commands,
        rgb=False,
        interface="joints",
        viewer=motion,
        on_step=motion.step,
    )
    actions = [s["action"] for s in row["trajectory"]]
    if actions != commands[: len(actions)]:
        raise ValueError("Unexpected change to frozen command stream")
    return {
        "seed": seed,
        "source": source,
        "integration_ms": row["integration_ms"],
        "executed": len(actions),
        "error_mm": round(dock.START_X + motion.details["final_travel_mm"] - target, 6),
        "commands_sha256": hashlib.sha256(json.dumps(commands).encode()).hexdigest(),
        "outcome": row["reason"],
        "journey": row["journey"],
        **motion.details,
        "physics": row["physics"],
    }


def shell(depth):
    """Independent hollow-body calculation using six disjoint panels in mm."""
    t = 1.5
    volume = 24 * 16 * 84 - 21 * 13 * 81
    panels = [
        # count, width, length, height, distance from midline, depth
        (2, t, 16, 84, (24 - t) / 2, 42),
        (2, 21, t, 84, 0, 42),
        (1, 21, 13, t, 0, t / 2),
        (1, 21, 13, t, 0, 84 - t / 2),
    ]
    moment = 0.074 * (depth**2 + (20**2 + 24**2) / 12)
    for count, width, length, height, x, z in panels:
        mass = 0.016 * width * length * height / volume
        moment += count * mass * (x**2 + z**2 + (width**2 + height**2) / 12)
    return {
        "core_depth_mm": depth,
        "com_mm": round((0.016 * 42 + 0.074 * depth) / 0.090, 8),
        "expected_pivot_kg_m2": moment * 1e-6,
    }


def probe_prefix(commands):
    """Eight frozen commands including grasp and the same submillimeter motion."""
    prefix = commands[0][:2]
    if prefix != commands[1][:2]:
        raise ValueError("A common pickup is required")
    with closing(Trial(dock.build(TASK, 0, 3))) as t:
        for action in prefix:
            t.act(action)
        q = [
            t.arm.solve(np.array([x, 150, 143]) / 1000).round(6).tolist() for x in (-99.62, -100.38)
        ]
    # 140 ms plus 50 ms settling nearly matches half the shallow period.
    prefix += [[*q[i % 2], 24, 140] for i in range(5)] + [[*q[0], 24, 220]]
    return prefix


def resonant(commands):
    """Probe the 0/1 departure threshold, then repeat against the 32/33 contact clock.

    The first 11 commands are identical. We use a privileged matching finish
    to test whether passive settling is possible within each time budget.
    No visual recognition or autonomous policy is evaluated.
    """
    prefix = probe_prefix(commands)
    prefix += [[*prefix[1][:-1], 5000]] * 3
    rows = []
    for source in (0, 1):
        path = prefix + commands[source][2:]
        for seed in (source, source + dock.CONTACT_START):
            for dt in STEPS:
                rows.append(probe_run(seed, dt, path))
    return {
        "scope": "Subthreshold resonance. Same 8 commands to measure the signal, then 3 x 5 s re-centering holds and a privileged four-command finish. No RGB inference. Both clocks receive the same input for each ballast.",
        "common_prefix_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
        "runs": rows,
    }


def probe_run(seed, dt, path):
    signal = {}
    peak = 0.0

    def sample(t):
        nonlocal peak
        if t.used <= 8:
            peak = max(peak, abs(t.data.qpos[0]))
        if t.used == 8:
            angle = t.data.qpos[1]
            x = dock.START_X + 1000 * t.data.qpos[0]
            signal.update(
                x_mm=round(float(x), 5),
                angle_deg=round(degrees(angle), 5),
                stripe_x_mm=round(float(x - 78 * sin(angle)), 5),
                clock_started=t.on_step.start is not None,
            )

    row = run(TASK, seed, 3, interface="joints", actions=path, dt=dt, rgb=False, on_step=sample)
    executed = [s["action"] for s in row["trajectory"]]
    if executed != path[: len(executed)]:
        raise ValueError("Changed resonant input")
    return {
        "seed": seed,
        "integration_ms": row["integration_ms"],
        "commands_sha256": hashlib.sha256(json.dumps(path).encode()).hexdigest(),
        "executed": len(executed),
        "peak_probe_travel_mm": round(float(1000 * peak), 5),
        "after_eight": signal,
        "elapsed_ms": row["journey"]["elapsed_ms"],
        "outcome": row["reason"],
        "warnings": row["physics"]["warnings"],
        "external": row["physics"]["external"],
    }


def audit(pair, level):
    seeds = (2 * pair, 2 * pair + 1)
    commands = {s: reference(s, level) for s in seeds}
    passive = []
    runs = []
    deadline_checks = []
    for seed in seeds:
        design = dock.build(TASK, seed, level)
        target, depth = dock.layout(seed, level)
        passive.append(
            {
                "seed": seed,
                "target_x_mm": target,
                "clearance": clearance(design),
                **shell(depth),
                "idle": [idle(design, dt, level=level) for dt in STEPS],
                "ring": [
                    ring(design, dt, condition=c)
                    for c in ("parked", "gliding", "native")
                    for dt in STEPS
                ],
            }
        )
        for dt in STEPS:
            for source in seeds:
                runs.append(measure(seed, level, source, commands[source], dt))
            if seed == seeds[0]:
                # Delay withdrawal by repeating the penultimate target for
                # five seconds. The ordinary monitor must end it mid-command.
                path = commands[seed]
                delay = path[-2][:-1] + [5000]
                deadline_checks.append(measure(seed, level, seed, [*path[:-1], delay], dt))
    return {
        "mujoco": mj.__version__,
        "level": level,
        "scope": "Passive calibration uses a 2 degree initial tilt, no robot contact. Parked fixes the rail. Gliding removes rail damping and dry friction. Native retains both. Error fractions use the small-angle damped period and initial mechanical energy.",
        "replay": "One source trajectory per seed. Replay unchanged on both payloads with the production grader. Only successes get an extra unscored second of coast. Delayed withdrawal holds the penultimate target for up to 5 s instead of withdrawing.",
        "passive": passive,
        "runs": runs,
        "delayed_withdrawal": deadline_checks,
        **({"resonant": resonant(commands)} if pair == 0 and level == 3 else {}),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--level", type=int, choices=(1, 2, 3), default=3)
    cli.add_argument("--pair", type=int, default=0)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = audit(args.pair, args.level)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
