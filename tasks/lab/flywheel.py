"""Coast an enclosed rotor to an index mark after a single wrist release."""

from math import cos, degrees, radians, sin
from random import Random

from .assembly import mm
from .core import Design
from .pads import PadFeedback

PROFILE = "flywheel-v1"
TWIST = "flywheel-twist-v1"
DAMPING = 0.0021
START_MARK = -45
DRIVE_LIMIT = 50
INERTIAS = (0.0016, 0.0032)
BRAKES = (0.0028, 0.00165)
TURNS = (90, -90, 75, -75, 105, -105)
CROSSED = ("independent", "offset")


def condition(seed):
    if type(seed) is not int or not 0 <= seed < 84:
        raise ValueError("Flywheel uses seeds 0–83")
    if seed >= 60:
        return "offset"
    if seed >= 36:
        return "independent"
    return ("fixed-drag", "paired-drag", "rated")[seed // 12]


def bearing(seed):
    """Keep the inertia fixed within each pair and reverse the drag independently."""
    if condition(seed) not in CROSSED:
        raise ValueError("Independent bearings require seeds 36–83")
    group, member = divmod((seed - 36) % 24, 4)
    order = Random(f"bearing:{group}")
    inertia = member // 2 ^ order.getrandbits(1)
    drag = member % 2 ^ order.getrandbits(1)
    return TURNS[group], INERTIAS[inertia], BRAKES[drag]


def fixture(seed):
    if condition(seed) in CROSSED:
        return bearing(seed)[:2]
    # Match the order of the previous twelve bearings in the rated trials.
    pair, member = divmod(seed - 12 if seed >= 24 else seed, 2)
    swap = Random(f"rotor:{pair}").getrandbits(1)
    return TURNS[pair % 6], INERTIAS[member ^ swap]


def zero_offset(seed):
    """Signed sensor error in mN m, shared by all four bearings at a given mark."""
    if condition(seed) != "offset":
        return 0.0
    return (0.95, -0.95, 0.45, -0.45, -0.75, 0.75)[(seed - 60) // 4]


class TwistPads(PadFeedback):
    """Angular impulse delivered by both pads about their midpoint, along world Z."""

    def __init__(self, t, offset=0.0):
        super().__init__(t.model, t.dt)
        self.positions = t.data.geom_xpos
        self.offset = offset

    def begin_command(self):
        super().begin_command()
        self.yaw = 0.0

    def contact(self, contact, wrench):
        super().contact(contact, wrench)
        for geom, sign in zip(contact.geom, (1, -1), strict=True):
            if geom not in self.index:
                continue
            left, right = self.index
            center = (self.positions[left] + self.positions[right]) * 0.5
            x, y = contact.pos[:2] - center[:2]
            force, torque = wrench.reshape(2, 3) @ contact.frame.reshape(3, 3)
            # mj_contactForce gives the force on geom[1] from geom[0].
            self.yaw += sign * self.dt * (x * force[1] - y * force[0] + torque[2])

    def finish_command(self):
        super().finish_command()
        # A constant sensor bias accrues over actual command time, even
        # without finger contact. It never feeds back into the physics.
        self.history[-1]["yaw_impulse_mnms"] = round(
            self.yaw * 1000 + self.offset * self.count * self.dt
        )


class Coast:
    """Track physical grasp and separation independently of action boundaries."""

    def __init__(self, t, observer):
        self.observer = observer
        self.handle = t.model.geom("handle").id
        self.last = None
        self.gripped = self.released = False
        self.drive = self.wait = 0
        self.tau = t.model.body("rotor").inertia[2] / t.model.dof_damping[0]

    def __call__(self, t):
        d = t.data
        if t.design.rate_limited and t.peak_speed > 1:
            t.error = t.error or "speed_limit"
        # A zero-load solver contact cannot steer the rotor. Count even tiny
        # loaded contacts to exclude correction by a long light brush.
        if t.force > 0:
            for a, b in d.contact.geom:
                if t.model.geom_contype[b] == 16:
                    a, b = b, a
                if t.model.geom_contype[a] == 16 and (b != self.handle or a not in t.pads.index):
                    t.error = t.error or "fixture_contact"
            if self.released:
                t.error = t.error or "recontact"
            else:
                self.gripped |= bool((t.pads.current[:, 0] > 0.05).all())
                turn, speed = degrees(d.qpos[0]), degrees(d.qvel[0])
                self.drive = max(self.drive, abs(turn))
                if self.drive > DRIVE_LIMIT:
                    t.error = t.error or "drive_limit"
                self.last = (t.ticks, turn, speed)
        elif self.last and t.ticks - self.last[0] >= round(0.020 / t.dt):
            self.released = True
            if not self.gripped:
                t.error = t.error or "no_grasp"
        if self.observer:
            self.observer(t)

    def wait_for_rest(self, t, clearance):
        if (
            t.error
            or not self.released
            or t.data.qpos[-2:].sum() < 0.052
            or t.arm.tip(t.data)[2] < clearance
        ):
            return False
        # Integrate the free bearing in MuJoCo, including the arm and contacts.
        # The analytic limit in grade() only prevents a transient pass.
        for _ in range(round(15 / t.dt)):
            if t.error or (abs(degrees(t.data.qvel[0])) < 2 and t.success()):
                break
            t._step()
            self.wait += 1
        return True

    def result(self, t):
        release = None
        if self.released:
            tick, turn, speed = self.last
            release = {
                "last_contact_tick": tick,
                "turn_deg": round(turn, 6),
                "speed_deg_s": round(speed, 6),
                "projected_rest_deg": round(float(turn + speed * self.tau), 6),
            }
        return {
            "gripped": self.gripped,
            "max_drive_deg": round(self.drive, 6),
            "release": release,
            "wait_ms": round(self.wait * t.dt * 1000, 5),
        }


def mark(name, angle, radius, length, width, z, finish):
    a = radians(angle)
    return (
        f'<geom name="{name}" type="box" pos="{mm(radius * cos(a), radius * sin(a), z)}" '
        f'euler="0 0 {a:.12g}" size="{mm(length / 2, width / 2, 0.15)}" '
        f'material="{finish}" contype="0" conaffinity="0"/>'
    )


def build(seed, level):
    if level not in (1, 2, 3):
        raise ValueError("Invalid flywheel level")
    target, inertia = fixture(seed)
    variant = condition(seed)
    independent = variant in CROSSED
    rated = variant == "rated" or independent
    start = START_MARK
    if independent:
        start = -148 if target > 0 else 32
        drag = bearing(seed)[2]
        bearings = (
            "The hidden inertia is 0.0016 or 0.0032 kg m². Independently the viscous drag is "
            "0.00165 or 0.0028 N m s/rad. Read both markings. The starting pointer varies. "
            "Each pad_history entry includes yaw_impulse_mnms, the signed net angular impulse "
            "delivered by both fingers about their midpoint over that command, including settling, "
            "rounded to the nearest 0.001 N m s. Positive is counterclockwise from above. "
        )
        if variant == "offset":
            bearings += (
                "The yaw sensor has an unknown constant torque offset up to ±0.001 N m, "
                "including in free space. It accumulates over actual motion and 50 ms of settling "
                "before rounding. One reported unit is 0.001 N m s. "
            )
    elif variant == "fixed-drag":
        drag = DAMPING
        bearings = (
            "The hidden inertia is 0.0016 or 0.0032 kg m². Viscous drag is 0.0021 N m s/rad. "
        )
    else:
        drag = BRAKES[INERTIAS.index(inertia)]
        bearings = (
            "The hidden rotor has either 0.0016 kg m² inertia with 0.0028 N m s/rad viscous drag "
            "or 0.0032 kg m² inertia with 0.00165 N m s/rad viscous drag. "
        )
    if rated:
        bearings += (
            "The servo stretches fast moves. Exceeding a measured joint speed ends the attempt. "
            "Limits are 2.175 rad/s for joints 1–4, 2.61 rad/s for 5–7 and 0.2 m/s per finger. "
        )
    tolerance = (10, 5, 2.5)[level - 1]
    parts = ['<body name="stand" pos="0 .15 0">']
    for name, radius, mid, half, finish in [
        ("foot", 110, 4, 4, "rubber"),
        ("drum", 104, 45, 37, "slate"),
        ("flange", 109, 84, 2, "steel"),
        ("scale", 109, 89, 3, "slate"),
        ("bearing", 19, 93, 1, "steel"),
    ]:
        parts.append(
            f'<geom type="cylinder" name="{name}" pos="{mm(0, 0, mid)}" '
            f'size="{mm(radius, half)}" material="{finish}" contype="1" conaffinity="2"/>'
        )
    parts.append(
        '<geom type="cylinder" name="axle" pos="0 0 .0945" size=".008 .0005" '
        'material="steel" contype="0" conaffinity="0"/>'
    )
    for i in range(72):
        angle = (-148 if independent else start) + i * 5
        if abs((angle - start - target + 180) % 360 - 180) <= 5:
            continue
        parts.append(mark(f"tick{i}", angle, 102, 9 if i % 3 == 0 else 4, 1, 92.15, "steel"))
    parts.append(mark("index", start + target, 100, 16, 14, 92.15, "teal"))
    parts.append("</body>")
    parts.append(f"""
    <body name="rotor" pos="0 .15 .10">
      <joint name="spin" type="hinge" axis="0 0 1" damping="{drag}"/>
      <inertial mass=".65" pos="0 0 0" diaginertia="{0.5 * inertia + 0.00012} {0.5 * inertia + 0.00012} {inertia}"/>
      <geom name="rim" type="cylinder" size=".09 .005" material="steel" contype="2" conaffinity="0"/>
      <geom name="disk" type="cylinder" pos="0 0 .006" size=".089 .001" material="slate" contype="2" conaffinity="0"/>
      <geom name="hub" type="cylinder" pos="0 0 .0155" size=".023 .0085" material="steel" contype="2" conaffinity="0"/>
      <geom name="handle" type="box" pos="0 0 .043" size=".014 .018 .019" material="amber" contype="2" conaffinity="0"/>
    """)
    parts.append(mark("pointer", start, 69, 38, 5, 7.15, "ivory"))
    parts.append("</body>")

    def observe(d):
        return {
            "turn_deg": round(degrees(d.qpos[0]), 5),
            "speed_deg_s": round(degrees(d.qvel[0]), 5),
        }

    def grade(d):
        final = d.qpos[0] + inertia / drag * d.qvel[0]
        return bool(
            abs(degrees(d.qpos[0]) - target) <= tolerance
            and abs(degrees(final) - target) <= tolerance
            and abs(degrees(d.qvel[0])) < 2
            and d.qpos[-2:].sum() >= 0.052
        )

    return Design(
        f"Spin the flywheel once so the ivory pointer coasts to the teal index within {tolerance} degrees. "
        "Read the shortest signed turn from the image. Major ticks are 15 degrees apart. "
        "Grip only the 28 by 36 by 38 mm orange tab at (0,150,143) mm with the fingertips. "
        "Both pads must grip. You may probe while holding. Stay within 50 degrees of the start while in contact. "
        "Release in motion. After 20 ms of separation never touch again. Open at least 52 mm and withdraw above 180 mm. "
        "The first view looks up the table (+Y), the second from +X with +Y to the right. "
        f"{bearings}"
        "The simulator waits for the wheel to coast after withdrawal. The pointer must settle "
        "below 2 degrees/s for 250 ms and its eventual rest angle must be inside the target.",
        "".join(parts),
        {},
        [],
        observe,
        grade,
        12,
        substeps=8,
        settle_ms=50,
        coupled_jaws=True,
        rate_limited=rated,
        sensor_profile=TWIST if independent else PROFILE,
        cameras={
            "top": {
                "pos": "-.09 -.15 .54",
                "xyaxes": ".957826 -.287348 0 .238326 .794420 .558657",
                "fovy": "31",
            },
            "side": {
                "pos": ".39 .26 .49",
                "xyaxes": "-.271460 .962450 0 -.688624 -.194227 .698622",
                "fovy": "31",
            },
        }
        if independent
        else {
            "top": {"pos": "0 -.16 .52", "xyaxes": "1 0 0 0 .80857 .58840", "fovy": "31"},
            "side": {"pos": ".40 .15 .48", "xyaxes": "0 1 0 -.707107 0 .707107", "fovy": "31"},
        },
    )
