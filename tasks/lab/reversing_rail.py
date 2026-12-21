"""Reversing Rail. Two sliders, an enclosed drive and one chance to unload."""

from math import degrees, radians
from random import Random

from . import pendulum_dock as dock
from . import pendulum_optics as look
from . import rail_hurdle, rail_shuttle
from .assembly import box, mm
from .core import Design

DEADLINE = (4500, 3000, 2450)
SLOTTED = range(32, 64)
PLAY = 0.004


def condition(seed):
    if seed in rail_hurdle.SEEDS:
        return "hurdle"
    if seed in rail_shuttle.BALLAST:
        return "ballast"
    if seed in rail_shuttle.SEEDS:
        return "shuttle"
    return "slotted" if seed in SLOTTED else "direct"


def layout(seed):
    """Adjacent twins vary one of drive ratio, return clearance or ballast."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Choose a nonnegative Reversing Rail seed")
    if seed in rail_shuttle.SEEDS:
        spec = rail_shuttle.insert(seed)
        return spec.target, spec.direction, spec.depth
    if seed in SLOTTED:
        seed -= SLOTTED.start
    rng = Random(f"reversing-rail-v1-{seed // 2}")
    target, ratio, depth = 85, 1.0, 66.45
    if seed >= 2:
        target = rng.choice((-1, 1)) * rng.randrange(65, 101, 5)
        ratio = rng.choice((0.8, 1.0, 1.25))
        depth = rng.uniform(*rng.choice(((15, 24), (60, 69))))
    if (seed % 2) ^ rng.getrandbits(1):
        ratio = -ratio
    return target, ratio, depth


def _frame(target):
    # The front carriage runs 80 mm ahead of the driver, with the graduated
    # rule translated by the same amount. The two end blocks span both rails.
    fixed = f'<body name="front_guide" pos="0 -.08 0">{look.fixed(target)}</body>'
    for x in (-204, 204):
        fixed += f'<geom type="box" name="post_{x}" pos="{mm(x, 110, 62)}" size=".011 .064 .062" material="catch_stop" contype="1" conaffinity="2"/>'
    for y in (146, 160):
        fixed += look._round((-193, y, 110), (193, y, 110), 3, "catch_rail", guide=True)
    # Opaque transmission cover between the two rails, outside both sweeps.
    fixed += box(0, 110, 109, 386, 30, 22, "slate")
    fixed += box(0, 110, 120.5, 385, 29, 1, "steel")
    for y in (94.9, 125.1):
        fixed += box(0, y, 110, 380, 0.2, 6, "catch_stop", paint=True)
    for x in (-178, -90, 0, 90, 178):
        fixed += look._round((x, 110, 121), (x, 110, 121.7), 2.4, "catch_stop")
    return fixed


def build(seed, level):
    target, ratio, depth = layout(seed)
    shuttle = rail_shuttle.insert(seed) if seed in rail_shuttle.SEEDS else None
    slotted = seed in SLOTTED or shuttle is not None
    if level not in (1, 2, 3):
        raise ValueError("Choose a Reversing Rail level from 1 to 3")
    z, inertia = dock.pendulum_inertia(depth)
    diag = " ".join(f"{i:.12g}" for i in inertia)
    world = (
        _frame(target)
        + f"""
    <body name="cart" pos="0 .07 .11">
      <joint name="travel" type="slide" axis="1 0 0" frictionloss="{dock.FRICTION}"
             damping=".65" solreffriction=".003 1" solimpfriction=".995 .999 .0001"/>
      <geom name="carriage" type="box" size=".025 .023 .012" mass=".25" material="catch_cup" contype="2" conaffinity="3"/>
      <geom name="axle" type="cylinder" size=".007 .0025" pos="0 -.0255 0" euler="1.570796327 0 0" mass=".01" material="catch_rail" contype="2" conaffinity="3"/>
      {look._bolt(-18, -23, 0, 3)}{look._bolt(18, -23, 0, 3)}
      {box(0, 24, 0, 24, 2, 4, "steel", paint=True)}
      {box(0, 0, 12.1, 2, 43, 0.2, "catch_index", paint=True)}
      <body name="pendulum" pos="0 -.036 0">
        <joint name="swing" type="hinge" axis="0 1 0" damping="{dock.DAMPING}"/>
        <inertial pos="0 0 {-z / 1000}" mass=".09" diaginertia="{diag}"/>
        <geom name="bar" type="box" pos="0 0 -.042" size=".012 .008 .042" material="catch_shoe" contype="2" conaffinity="3"/>
        {look.pendulum()}
      </body>
    </body>
    <body name="driver" pos="0 .15 .11">
      <joint name="drive" type="slide" axis="1 0 0" damping=".15"/>
      <geom type="box" size=".025 .023 .012" mass=".06" material="catch_stop" contype="2" conaffinity="3"/>
      <geom name="handle" type="box" size=".014 .018 .021" pos="0 0 .033" mass=".06" material="catch_latch" contype="2" conaffinity="3"/>
      {look.carriage()}
      {box(0, -24, 0, 24, 2, 4, "steel", paint=True)}
    </body>"""
    )
    # A passive, two-way mechanical constraint. Only the Panda is actuated.
    coupling = f"""<joint name="transmission" joint1="travel" joint2="drive"
        polycoef="0 {ratio} 0 0 0" solref=".003 1" solimp=".995 .999 .0001"/>"""
    tol, limit, deadline = dock.TOLERANCE[level - 1], dock.SWING_DEG[level - 1], DEADLINE[level - 1]
    if shuttle:
        world += rail_shuttle.fixture(shuttle)
        deadline = rail_shuttle.DEADLINE[level - 1]
    hurdle = seed in rail_hurdle.SEEDS
    if hurdle:
        world += rail_hurdle.fixture(seed)

    def observe(d):
        return {
            "driver_mm": round(1000 * float(d.qpos[2]), 3),
            "cart_mm": round(1000 * float(d.qpos[0]), 3),
            "swing_deg": round(degrees(d.qpos[1]), 3),
            "cart_mm_s": round(1000 * float(d.qvel[0]), 3),
            "swing_rad_s": round(float(d.qvel[1]), 4),
        }

    def grade(d):
        return (
            abs(1000 * d.qpos[0] - target) <= tol
            and abs(d.qvel[0]) <= 0.005
            and (not slotted or abs(d.qvel[2]) <= 0.005)
            and abs(d.qpos[1]) <= radians(limit)
            and abs(d.qvel[1]) <= radians(limit) * 12
            and d.qpos[-2:].sum() >= 0.045
        )

    drive = (
        rail_shuttle.instruction()
        if shuttle
        else (
            "A hidden drive moves the front carriage in the same or opposite direction "
            "at 0.8, 1 or 1.25 times the handle travel. Probe it before delivery. "
        )
    )
    prompt = (
        f"Deliver the BLUE front carriage from X=0 to X={target} mm (teal mark). "
        "Only touch the ORANGE rear handle with the fingers. Both sliders start at X=0. "
        f"{drive}"
        "The suspended load has unknown internal ballast. Avoid the end stops. "
        "Handle centre (0,150,143) mm, size 28 by 36 by 42 mm. X points right. "
        "One delivery only. The first command ending after hand contact with jaws open "
        "at least 45 mm and wrist tip at or above 165 mm commits the result. "
        f"Hold within {tol} mm and {limit} degrees of vertical below 5 mm/s and "
        f"{radians(limit) * 12:.3f} rad/s for 250 ms after this command. Finish within "
        f"{deadline} ms of first contact above 0.1 N including the hold. "
        "Each command adds 50 ms settling. Forces resolve 0.1 N and impulses 0.01 N s."
    )
    x = target / ratio
    reverse = x < 0
    middle, move, brake = (-94.9512, 730, 230) if reverse else (72.7519, 950, 320)
    path = [
        (0, 150, 203, 60, 560),
        (0, 150, 143, 60, 430),
        (0, 150, 143, 28.5, 260),
        (12, 150, 143, 24, 180),
        (middle * abs(x) / 85, 150, 143, 24, move),
        (x, 150, 143, 24, brake),
        (x, 150, 203, 54, 240),
    ]
    tendon = ""
    if slotted:
        # A drive pin in a slot. Relative travel is in metres at
        # the output. Both sliders remain free to coast between the flanks.
        coupling = ""
        right = shuttle.clearance / 1000 if shuttle else PLAY
        tendon = f"""<fixed name="drive_slot" limited="true" range="{-right} {PLAY}"
            solreflimit=".003 1" solimplimit=".995 .999 .0001">
            <joint joint="travel" coef="1"/>
            <joint joint="drive" coef="{-ratio}"/>
        </fixed>"""
    if shuttle:
        path = [*path[:3], *rail_shuttle.reference(shuttle)]
        if hurdle:
            prompt += (
                " After visiting the amber mark, swing the hanging bar over the thin "
                "orange hurdle on the ruler without touching it. Read its location from RGB. "
                "The 24 mm wide bar extends 84 mm below a pivot at height 110 mm. "
                "The hurdle is 3 mm wide and reaches 27 mm above the table. "
                "An upright bar will collide. Brake the swing before release."
            )
    elif slotted:
        prompt += (
            " The drive pin starts centred in an 8 mm slot on the output carriage."
            " It travels 4 mm freely at the output before pushing the load."
            " Reversing can require taking up all 8 mm. Both sliders must stay"
            " below 5 mm/s during the final hold."
        )
        end = (target + (4 if target > 0 else -4)) / ratio
        path = [*path[:3], (10, 150, 143, 24, 180)]
        if end > 0:
            path.append((10, 150, 143, 24, 190))
        path.extend(
            [
                (end, 150, 143, 24, 1120 if end < 0 else 840),
                (end + (-2 if end < 0 else 1.5), 150, 170, 48, 110),
            ]
        )
    return Design(
        prompt,
        world,
        {},
        ["transport"],
        observe,
        grade,
        16,
        reference_skills={"transport": path},
        assets=look.ASSETS,
        cameras=look.CAMERAS,
        coupled_jaws=True,
        # A reversal can strike either slot flank at speed. Resolve the
        # shuttle's compression peak twice as often as the original slot.
        substeps=16 if hurdle or seed in rail_shuttle.BALLAST else 8 if shuttle else 4,
        settle_ms=50,
        sensor_profile=dock.CONTACT_PROFILE,
        contact_deadline_ms=deadline,
        equalities=coupling,
        tendons=tendon,
    )


class Journey(dock.Journey):
    """Measure linkage deflection and prevent two attempts in one blind plan."""

    def __init__(self, trial, level, observer):
        super().__init__(trial, level, observer)
        self.left = self.right = 0.0
        self.station = None
        if trial.design.tendons:
            slot = trial.model.tendon("drive_slot")
            lower, upper = trial.model.tendon_range[slot.id]
            self.left, self.right = float(upper), -float(lower)
            self.ratio = -float(trial.model.wrap_prm[trial.model.tendon_adr[slot.id] + 1])
            if self.left != self.right:
                marker = trial.model.geom("index_tile")
                self.station = float(marker.pos[0])
                self.radius = float(marker.size[0])
                self.posts.add(trial.model.geom("rail_collar").id)
                self.dwell = self.longest_dwell = 0
                self.duration = round(rail_shuttle.DWELL_MS / (trial.dt * 1000))
                self.route_clear = False
        else:
            self.ratio = trial.model.equality("transmission").data[1]
        self.deflection = 0.0
        self.crossing = rail_hurdle.Crossing.from_model(trial.model)

    def __call__(self, t):
        relative = t.data.qpos[0] - self.ratio * t.data.qpos[2]
        delta = max(relative - self.left, -relative - self.right)
        if self.station is not None:
            if abs(t.data.qpos[0] - self.station) <= self.radius and self.grasp:
                self.dwell += 1
                self.longest_dwell = max(self.dwell, self.longest_dwell)
                if self.dwell >= self.duration:
                    self.route_clear = True
            else:
                self.dwell = 0
        self.deflection = max(self.deflection, delta)
        if delta > 0.001:
            t.error = t.error or "transmission_overload"
        if self.crossing:
            self.crossing.sample(t, self.route_clear)
        super().__call__(t)

    def committed(self, t):
        return (
            self.start is not None
            and t.data.qpos[-2:].sum() >= 0.045
            and t.arm.tip(t.data)[2] >= 0.165
        )

    def result(self, t):
        result = {**super().result(t), "peak_link_error_mm": round(1000 * self.deflection, 6)}
        if self.left:
            result["driver_mm_s"] = round(float(t.data.qvel[2]) * 1000, 5)
        if self.crossing:
            result.update(self.crossing.result())
        if self.station is not None:
            result.update(
                index_visited=self.route_clear,
                index_dwell_ms=round(self.longest_dwell * t.dt * 1000, 3),
            )
        return result
