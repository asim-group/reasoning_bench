"""Transport a rail-mounted pendulum and release it with little residual swing."""

from math import degrees, radians
from random import Random

import numpy as np

from . import dock_damper
from . import pendulum_optics as look
from .assembly import mm
from .core import Design

START_X = -100
CART_MASS = 0.260
DAMPING = 0.00009
FRICTION = 0.38
DEADLINE = (4500, 2450, 1800)
CONTACT_START = 32
CONTACT_PROFILE = "dock-contact-v1"
CONTACT_DEADLINE = tuple(ms + 150 for ms in DEADLINE)
TOLERANCE = (6, 4, 2.5)
SWING_DEG = (3, 1.8, 1)


class Journey:
    """Track deadline, unintended contacts and residual swing at the solver rate."""

    def __init__(self, trial, level, observer):
        self.observer = observer
        self.loaded = trial.design.sensor_profile == CONTACT_PROFILE
        deadline = CONTACT_DEADLINE if self.loaded else DEADLINE
        limit_ms = trial.design.contact_deadline_ms or deadline[level - 1]
        self.limit = round(limit_ms / (trial.dt * 1000))
        self.start = None
        self.peak = 0.0
        self.hold = self.longest = 0
        self.grip = trial.model.geom("handle").id
        self.posts = {trial.model.geom(f"post_{x}").id for x in (-204, 204)}
        self.fingers = {trial.model.body(f"jaw_{s}").id for s in ("left", "right")}
        self.grasp = False
        self.route_clear = True

    def __call__(self, t):
        d, m = t.data, t.model
        self.peak = max(self.peak, abs(degrees(d.qpos[1])))
        if self.start is None and (t.force > 0.1 if self.loaded else abs(d.qpos[0]) >= 0.0005):
            self.start = t.ticks
        if not t.error and self.start is not None and t.ticks - self.start > self.limit:
            t.error = "transport_deadline"
        # Only fingers against the handle may move the cart. Count true
        # post contacts, including a stop touched between two actions.
        for a, b in d.contact.geom:
            if a in self.posts or b in self.posts:
                t.error = t.error or "end_stop"
            if m.geom_contype[b] == 16:
                a, b = b, a
            if m.geom_contype[a] == 16:
                if b != self.grip or m.geom_bodyid[a] not in self.fingers:
                    t.error = t.error or "fixture_contact"
                else:
                    self.grasp = True
        if self.route_clear and self.start is not None and t.success() and t.arm.tip(d)[2] >= 0.165:
            self.hold += 1
            self.longest = max(self.longest, self.hold)
        else:
            self.hold = 0
        if self.observer:
            self.observer(t)

    def result(self, t):
        return {
            "elapsed_ms": None
            if self.start is None
            else round((t.ticks - self.start) * t.dt * 1000, 3),
            "peak_swing_deg": round(self.peak, 5),
            "longest_hold_ms": round(self.longest * t.dt * 1000, 3),
            "handle_contact": self.grasp,
        }


def layout(seed, level):
    if type(seed) is not int or seed < 0 or level not in (1, 2, 3):
        raise ValueError("Choose a nonnegative seed and a level from 1 to 3")
    if dock_damper.condition(seed):
        return dock_damper.layout(seed)
    # Keep the mechanism identical across matched camera conditions.
    if look.shifted(seed):
        seed -= CONTACT_START
    if seed >= CONTACT_START:
        seed -= CONTACT_START
    rng = Random(f"pendulum-dock-{seed // 2}")
    target = 85 if seed < 2 else rng.randrange(60, 106, 5)
    depths = (16, 68) if seed < 2 else (rng.randint(15, 24), rng.randint(60, 69))
    return target, depths[(seed % 2) ^ rng.getrandbits(1)]


def pendulum_inertia(depth):
    """Uniform 1.5 mm shell minus its cavity, plus an immobilised dense insert."""
    outer = np.array([24.0, 16.0, 84.0])
    inner = outer - 3
    core = np.array([20.0, 12.0, 24.0])
    mass = 0.016 + 0.074
    z = (42 * 0.016 + depth * 0.074) / mass
    density = 0.016 / (outer.prod() - inner.prod())
    inertia = np.zeros(3)
    for dims, m, offset in (
        (outer, density * outer.prod(), 42 - z),
        (inner, -density * inner.prod(), 42 - z),
        (core, 0.074, depth - z),
    ):
        inertia += m * (dims @ dims - dims**2) / 12
        inertia[:2] += m * offset**2
    return z, inertia * 1e-6


def build(slug, seed, level):
    target, depth = layout(seed, level)
    z, inertia = pendulum_inertia(depth)
    diag = " ".join(f"{i:.12g}" for i in inertia)
    tol, limit = TOLERANCE[level - 1], SWING_DEG[level - 1]
    world = look.fixed(target)
    for x in (-204, 204):
        world += f'<geom type="box" name="post_{x}" pos="{mm(x, 150, 62)}" size=".011 .024 .062" material="catch_stop" contype="1" conaffinity="2"/>'
    world += f"""
    <body name="cart" pos="-.1 .15 .11">
      <joint name="travel" type="slide" axis="1 0 0" frictionloss="{FRICTION}"
             damping=".65" solreffriction=".003 1" solimpfriction=".995 .999 .0001"/>
      <geom name="carriage" type="box" size=".025 .023 .012" mass=".19" material="catch_cup" contype="2" conaffinity="3"/>
      <geom name="handle" type="box" size=".014 .018 .021" pos="0 0 .033" mass=".06" material="catch_latch" contype="2" conaffinity="3"/>
      <geom name="axle" type="cylinder" size=".007 .0025" pos="0 -.0255 0" euler="1.570796327 0 0" mass=".01" material="catch_rail" contype="2" conaffinity="3"/>
      {look.carriage()}
      <body name="pendulum" pos="0 -.036 0">
        <joint name="swing" type="hinge" axis="0 1 0" damping="{DAMPING}"/>
        <inertial pos="0 0 {-z / 1000}" mass=".09" diaginertia="{diag}"/>
        <geom name="bar" type="box" pos="0 0 -.042" size=".012 .008 .042" material="catch_shoe" contype="2" conaffinity="3"/>
        {look.pendulum()}
      </body>
    </body>"""

    def observe(d):
        return {
            "cart_mm": round(START_X + 1000 * float(d.qpos[0]), 3),
            "swing_deg": round(degrees(d.qpos[1]), 3),
            "cart_mm_s": round(1000 * float(d.qvel[0]), 3),
            "swing_rad_s": round(float(d.qvel[1]), 4),
        }

    def grade(d):
        return (
            abs(START_X + 1000 * d.qpos[0] - target) <= tol
            and abs(d.qvel[0]) <= 0.005
            and abs(d.qpos[1]) <= radians(limit)
            and abs(d.qvel[1]) <= radians(limit) * 12
            and d.qpos[-2:].sum() >= 0.045
        )

    prompt = (
        f"Move the orange handle along X from -100 to {target} mm. Release and withdraw. "
        f"Keep the cart within {tol} mm of the target and the pendulum within {limit} degrees "
        f"of vertical for 250 ms, moving below 5 mm/s and {radians(limit) * 12:.3f} rad/s. "
        f"Finish the hold within {DEADLINE[level - 1]} ms after the cart first moves "
        "0.5 mm from its start. The sealed pendulum has unknown internal ballast. "
        "Only the fingers may touch the handle. Avoid all other contacts and the end stops. "
        "Handle centre (-100,150,143) mm, size 28 by 36 by 42 mm. Open to at least 45 mm after delivery. "
        "Each command adds a 50 ms settling interval. X points right in both images."
    )
    contact_limit = None
    if seed >= CONTACT_START:
        if seed in dock_damper.FAST_PAIR and level == 3:
            contact_limit = dock_damper.FAST_LIMIT_MS
        prompt = prompt.replace(
            f"{DEADLINE[level - 1]} ms after the cart first moves 0.5 mm from its start.",
            f"{contact_limit or CONTACT_DEADLINE[level - 1]} ms of first hand contact above 0.1 N.",
        ) + (
            " The 250 ms check starts after a command and its settling interval."
            " Force readings have 0.1 N steps and impulses have 0.01 N s steps."
        )
    deep = depth > 42
    travel = [
        (-100, 150, 143, 60, 560),
        (-100, 150, 143, 24, 260),
        (-88, 150, 143, 24, 180),
        (target + (34.6832 if deep else -5.503), 150, 143, 24, 810 if deep else 690),
        (target, 150, 143, 24, 130 if deep else 160),
        (target, 150, 203, 54, 240),
    ]
    design = Design(
        prompt,
        world,
        {},
        ["transport"],
        observe,
        grade,
        16,
        reference_skills={"transport": travel},
        assets=look.ASSETS,
        cameras=look.cameras(seed),
        coupled_jaws=True,
        substeps=4,
        settle_ms=50,
        sensor_profile=CONTACT_PROFILE if seed >= CONTACT_START else None,
        contact_deadline_ms=contact_limit,
    )
    return dock_damper.attach(design, seed) if dock_damper.condition(seed) else design
