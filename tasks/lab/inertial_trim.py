"""Use acceleration to move an unactuated captive slider in a sealed carrier."""

from math import acos, cos, degrees, radians
from random import Random

import numpy as np

from .assembly import box, drop, lift, mm, xyz
from .ballast_bridge import reactions
from .core import Design

ASSETS = """
<material name="trim_case" rgba=".045 .29 .235 1" specular=".52" shininess=".5"/>
<material name="trim_grip" rgba=".955 .52 .075 1" specular=".21"/>
<material name="trim_foot" rgba=".16 .21 .25 1" specular=".68" shininess=".45"/>
<material name="trim_index" rgba=".94 .89 .73 1"/>
"""
HOME = (0, -85, 48)
SUPPORTS = ("left_stop", "right_stop")
LEVEL_TRANSPORT_START = 24
WIDE_VIEW_START = 48
MIN_UP = cos(radians(1.5))


class RailTrace:
    """Evaluator-only substep checks. Joint limits have no contact geom depth."""

    def __init__(self, trial, observer, *, level_transport=False):
        joint = trial.model.joint("rail")
        self.q = int(joint.qposadr[0])
        self.v = int(joint.dofadr[0])
        self.limit = float(joint.range[1])
        self.observer = observer
        self.orientation = trial.data.body("carrier").xmat if level_transport else None
        self.min_up = 1.0
        self.travel = self.speed = self.impact = 0.0
        self.touching = False
        self.shifts = []

    def __call__(self, trial):
        distance = abs(float(trial.data.qpos[self.q]))
        velocity = abs(float(trial.data.qvel[self.v]))
        self.travel = max(self.travel, distance)
        self.speed = max(self.speed, velocity)
        if distance >= self.limit and not self.touching:
            self.impact = max(self.impact, velocity)
        self.touching = distance >= self.limit
        if not trial.error and (velocity > 0.8 or distance > self.limit + 0.0013):
            trial.error = "rail_limit"
        if self.orientation is not None:
            # The carrier's local Z axis must remain near world up even
            # between two apparently level command endpoints. Yaw is free.
            self.min_up = min(self.min_up, float(self.orientation[8]))
            if not trial.error and self.min_up < MIN_UP:
                trial.error = "tilt_limit"
        if self.observer is not None:
            self.observer(trial)

    def sample(self, trial):
        self.shifts.append(round(float(trial.data.qpos[self.q]) * 1000, 4))

    def result(self, trial):
        return {
            **(
                {"peak_tilt_deg": round(degrees(acos(max(-1, self.min_up))), 5)}
                if self.orientation is not None
                else {}
            ),
            "after_command_mm": self.shifts,
            "final_mm": round(float(trial.data.qpos[self.q]) * 1000, 4),
            "peak_speed_m_s": round(self.speed, 5),
            "peak_impact_speed_m_s": round(self.impact, 5),
            "peak_compression_mm": round(max(0, self.travel - self.limit) * 1000, 5),
        }


def result(row):
    """Compute the final, post-episode load report from measured support forces."""
    weight = row["support_loads"]["weight_n"]
    force = sum(
        r["force_n"]
        for r in row["support_loads"]["vertical_contacts_n"]
        if r["support"] == "right_stop" and r["part"] == "carrier"
    )
    target = layout(row["seed"], row["level"])[1]
    return {
        "seed": row["seed"],
        "target_percent": round(100 * target, 2),
        "load_percent": round(100 * force / weight, 3),
        "error_pp": round(100 * (force / weight - target), 3),
        "slider_mm": row["rail_trace"]["final_mm"],
    }


# Nominal durations for the reachability witness, indexed by dry friction,
# damping and direction. The public calibration paths never use this table.
PULSES = {
    (0.22, 0.35, -1): (470, 480, 450),
    (0.22, 0.35, 1): (470, 480, 450),
    (0.10, 0.35, -1): (630, 650, 600),
    (0.10, 0.35, 1): (620, 650, 600),
    (0.22, 0.70, -1): (410, 420, 390),
    (0.22, 0.70, 1): (410, 420, 390),
    (0.10, 0.70, -1): (510, 540, 480),
    (0.10, 0.70, 1): (510, 540, 480),
}


def layout(seed, level):
    # Keep one paired set physically identical so the camera change can
    # be measured without changing the guide, targets or support position.
    if WIDE_VIEW_START <= seed < WIDE_VIEW_START + 24:
        seed -= 24
    group, variant = divmod(seed, 8)
    rng = Random(f"trim-{level}-{group // 3}")
    y = rng.choice((70, 80, 90))
    sign = rng.choice((-1, 1)) * (-1 if variant % 4 >= 2 else 1)
    target = round(0.5 + sign * (0.12, 0.08, 0.16)[group % 3], 2)
    settings = [(0.10, 0.35), (0.22, 0.35), (0.10, 0.70), (0.22, 0.70)]
    if group >= 3:
        rng.shuffle(settings)
    elif rng.randrange(2):
        settings = [settings[i] for i in (1, 0, 3, 2)]
    friction, damping = settings[(variant // 4) * 2 + variant % 2]
    return y, target, friction, damping


def _case(friction, damping):
    # The outer collision shell bounds the entire path of the internal carriage.
    # The steel block runs on a prismatic guide, with no free rotation or drive.
    world = box(0, 0, 0, 190, 42, 30, "trim_case", 0.10)
    world += box(0, 0, 33, 40, 30, 36, "trim_grip", 0.03)
    world += box(0, 0, 51.1, 37, 27, 0.2, "rubber", paint=True)
    for s in (-1, 1):
        world += box(s * 90, 0, 15.1, 7, 41, 0.2, "trim_foot", paint=True)
        for t in (-1, 1):
            world += (
                f'<geom type="cylinder" size=".0017 .0002" material="steel" mass="0" '
                f'pos="{mm(s * 90, t * 15, 15.25)}" contype="0" conaffinity="0"/>'
            )
        world += box(s * 60, 0, 15.1, 1, 42, 0.2, "trim_index", paint=True)
        world += box(s * 60, -21.05, 0, 1, 0.1, 30, "trim_index", paint=True)
    world += f"""
    <body name="slider">
      <joint name="rail" type="slide" axis="1 0 0" limited="true" range="-.055 .055"
             damping="{damping}" frictionloss="{friction}"
             solreffriction=".004 1" solimpfriction=".99 .999 .0005"
             solreflimit=".004 1" solimplimit=".99 .999 .0004"/>
      <inertial pos="0 0 0" mass=".130" diaginertia=".00001366 .00001366 .0000195"/>
    </body>"""
    return f'<body name="carrier" pos="0 -.085 .015"><freejoint/>{world}</body>'


def _stand(y, level_transport):
    world = box(0, y, 3, 174, 64, 6, "trim_foot")
    for s, name in zip((-1, 1), SUPPORTS, strict=True):
        world += f'<body name="{name}" pos="{mm(60 * s, y, 0)}">'
        world += box(0, 0, 22, 18, 50, 32, "trim_foot")
        world += box(0, 0, 39, 1, 42, 2, "steel")
        world += box(0, -25.1, 23, 1, 0.2, 28, "trim_index", paint=True)
        world += "</body>"
    if level_transport:
        # A flush ruler on the vertical face stays visible at touchdown.
        world += box(0, y - 32.05, 3, 154, 0.1, 5.8, "trim_index", paint=True)
        for i in range(-14, 15):
            height = 5 if i % 2 == 0 else 2.5
            world += box(
                i * 5, y - 32.15, 5.75 - height / 2, 1.2, 0.1, height, "rubber", paint=True
            )
    else:
        world += box(0, y - 27, 6.1, 154, 8, 0.2, "trim_index", paint=True)
        for i in range(-14, 15):
            world += box(
                i * 5, y - 25, 6.25, 0.65, 6 if i % 2 == 0 else 3, 0.1, "trim_foot", paint=True
            )
    return world


def build(slug, seed, level):
    if (
        slug != "inertial-trim"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    y, target, friction, damping = layout(seed, level)
    world = _case(friction, damping) + _stand(y, seed >= LEVEL_TRANSPORT_START)
    tol = (0.04, 0.025, 0.015)[level - 1]
    skills = {"lift": lift(*HOME), "seat": drop(0, y, 88)}
    for dx in (-100, -60, 0, 60, 100):
        skills[f"move_{dx}"] = [(dx, -85, 195, 34, 1200)]
    private = dict(skills)
    direction = 1 if target > 0.5 else -1
    key = f"move_{direction * 100}"
    duration = PULSES[friction, damping, direction][seed // 8 % 3]
    private[key] = [(direction * 100, -85, 195, 34, duration)]
    ref = ["lift", f"move_{-direction * 100}", key, "move_0", "seat"]

    def observe(d):
        return {"carrier": (xyz(d, "carrier").round(1) + 0.0).tolist()}

    def grade(d):
        carrier = d.body("carrier")
        if (
            np.max(abs(xyz(d, "carrier") - [0, y, 55])) > 1.0
            or np.trace(carrier.xmat.reshape(3, 3)) < 1 + 2 * np.cos(np.deg2rad(1.5))
            or np.linalg.norm(carrier.cvel) > 0.02
            or abs(d.joint("rail").qvel[0]) > 0.001
        ):
            return False
        forces = reactions(d, "carrier", SUPPORTS)
        weight = -d.model.opt.gravity[2] * d.model.body_subtreemass[carrier.id]
        return (
            abs(sum(forces.values()) / weight - 1) < 0.01
            and abs(forces["right_stop"] / weight - target) <= tol
        )

    prompt = (
        f"Place the sealed carrier level at (0,{y},55) mm within 1 mm on each axis. "
        f"The right bearing must carry {100 * target:g}% of the weight within {100 * tol:g} percentage points. "
        "The other bearing carries the rest. The two bearing centers are at X=-60 and +60 mm. "
        "The carrier has a 130 g centered housing and a 130 g internal mass on a passive X rail. "
        "It starts in the middle and can travel 55 mm either way. The rail has unknown dry friction "
        "and damping. Adjust the distribution by accelerating and braking while holding the carrier. "
        "Each command ends with 300 ms of settling. Rail speed above 0.8 m/s or stop compression "
        "above 1.3 mm ends the trial. "
        "Use the settled pad moment to estimate the shift. Grip the amber handle at (0,-85,48) mm. "
        "It is 33 mm above the carrier center. Finish in the original orientation within 1.5 degrees."
    )
    cameras = {"top": {"fovy": "62" if seed >= WIDE_VIEW_START else "34"}, "side": {}}
    if seed >= LEVEL_TRANSPORT_START:
        prompt += " Keep the carrier level throughout. Tilt beyond 1.5 degrees ends the trial immediately."
        prompt += (
            " The third camera looks at the bearings from the front. Ruler ticks are 5 mm apart."
        )
        cameras["detail"] = {"pos": "0 -.49 .19", "xyaxes": "1 0 0 0 .262 .965", "fovy": "24"}
    return Design(
        prompt,
        world,
        skills,
        ref,
        observe,
        grade,
        4,
        assets=ASSETS,
        substeps=4,
        reference_skills=private,
        precision_load_cell=True,
        cameras=cameras,
        template_hint="waypoint_xyz_mm contains neutral motion anchors. You can change their timing and joint angles.",
    )
