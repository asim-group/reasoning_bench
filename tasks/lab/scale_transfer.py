"""One physical lift, one placement and an unsupported balance hold."""

from collections import deque
from math import degrees
from random import Random
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from balance import scene
from balance.layout import Layout

from . import gimbal
from .core import Design

PROFILE = "scale-transfer-v1"
CAMERAS = {
    "top": {
        "pos": "0 -.66 .85",
        "xyaxes": "1 0 0 0 .69441489 .71957485",
        "projection": "perspective",
        "fovy": "38",
    },
    "side": {"pos": ".135 -.48 .57", "xyaxes": "1 0 0 0 .49225505 .87045101", "fovy": "25"},
}
MARKS = (240, 216, 192, 168, 228, 204, 180, 156)
MASSES = (120, 200)


def condition(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("Scale Transfer requires a nonnegative integer seed")
    if seed >= gimbal.PLANAR_START:
        return "planar"
    if seed >= 80:
        return "gimbal"
    if seed < 16:
        return "centered"
    return "offset" if seed < 48 else "offset-moment"


def load_case(seed):
    variant = condition(seed)
    if variant == "planar":
        return gimbal.planar(seed, MARKS)
    if variant == "gimbal":
        return gimbal.load(seed, MARKS)
    if variant == "centered":
        return *fixture(seed), 0
    # Repeat the same four physical cases with and without the torque sensor.
    block, item = divmod((seed - 16) % 32, 4)
    pair, twin = divmod(item, 2)
    order = Random(f"transfer-load:{block}").getrandbits(1)
    side = Random(f"transfer-offset:{block}:{pair}").getrandbits(1)
    return MARKS[block], MASSES[pair ^ order], (-7, 7)[twin ^ side]


def fixture(seed):
    if type(seed) is not int or not 0 <= seed < len(MARKS) * 2:
        raise ValueError("Scale Transfer uses seeds 0–15")
    group, twin = divmod(seed, 2)
    return MARKS[group], MASSES[twin ^ Random(f"transfer:{group}").getrandbits(1)]


def instrument(mark, mass, offset=0):
    root = ET.fromstring(scene.xml(Layout(2, (mass / 1000, 0.1, 0.1))))
    world = root.find("worldbody")
    for name in ("cube1", "cube2"):
        world.remove(world.find(f"body[@name='{name}']"))
    cube = world.find("body[@name='cube0']")
    cube.set("pos", ".12 -.115 .025")
    if offset:
        # Four solid vertical quadrants centered at (i*a, j*a), a=12.5 mm,
        # have masses m(1+i*x/a)(1+j*y/a)/4. E[XY]=xy, so the inertia
        # about the displaced COM stays diagonal. One zero offset gives halves.
        dx, dy = offset if isinstance(offset, tuple) else (offset, 0)
        x, y = dx / 1000, dy / 1000
        kg = mass / 1000
        axial = kg * 0.05**2 / 6
        ixx = axial - kg * y * y
        iyy = axial - kg * x * x
        izz = axial - kg * (x * x + y * y)
        if x and y:
            # A matte worktop should not mirror a second set of dial markings.
            root.find(".//material[@name='oak']").set("reflectance", "0")
        cube.find("geom[@name='cube0']").set("mass", "0")
        cube.insert(
            0,
            ET.Element(
                "inertial",
                pos=f"{x or 0} {y or 0} 0",
                mass=str(kg),
                diaginertia=f"{ixx} {iyy} {izz}",
            ),
        )
    ref = world.find(".//body[@name='reference']")
    ref.set("pos", f"{-mark / 1000} 0 .0335")
    ref.remove(ref.find("joint"))
    root.find("actuator").clear()
    # Free joint trajectories can reach behind the scale. Let the moving
    # weight and Panda collide with the dial, pointer, posts and ballast.
    # Keep paint and sub-millimetre trim off the collision surface.
    beam = world.find("body[@name='beam']")
    for body in (
        world,
        beam,
        beam.find("body[@name='counterweight']"),
        beam.find("body[@name='yoke']"),
    ):
        for part in body.findall("geom"):
            if part.get("contype") != "0" or part.get("material") == "backdrop":
                continue
            if part.get("mesh") or min(map(float, part.get("size").split())) >= 0.0005:
                part.set("conaffinity", "18")
    ET.SubElement(world, "camera", name="side", **CAMERAS["side"])
    if isinstance(offset, tuple):
        gimbal.fit(world, beam)
    return ET.tostring(root, encoding="unicode")


def build(seed, level):
    if level not in (1, 2, 3):
        raise ValueError("Choose Scale Transfer level 1, 2 or 3")
    mark, mass, offset = load_case(seed)
    variant = condition(seed)
    planar = variant == "planar"
    two_axis = variant in ("gimbal", "planar")
    tolerance = (6, 3, 0.6 if planar else 1.5)[level - 1]
    roll_limit = 0.45 if planar and level == 3 else 0.75
    cameras = {**CAMERAS, "end": gimbal.END} if two_axis else CAMERAS
    if planar:
        cameras["top"] = {**CAMERAS["top"], "pos": gimbal.mount(seed)}
    description = (
        f"The reference is {mark} mm left of the pivot."
        if level < 3
        else (
            "Read the reference distance from the left half of the beam. Possible marks in mm are "
            + ", ".join(map(str, MARKS))
            + "."
        )
    )
    prompt = (
        "Balance the workshop scale using one lift and one placement. The loose 50 mm cube "
        "is centered at (120,-115,25) mm. Its hidden mass is 120 or 200 g. "
        "Only the two finger pads may touch the cube. Lift its center above Z=100 mm "
        "with at least 0.5 N per pad for 50 ms and weigh it in the air. Avoid touching the worktop. "
        "The captive left reference weighs 100 g. "
        + description
        + " Pivot (0,100,180) mm. Beam along X, rotation about world Y. The left stop is at -18 degrees. "
        "The mat is 8.5 mm above the beam center plane and 70 mm wide. "
        "Set the cube gently on the right, aligned to the slope. Never touch the rig with the arm. "
        "Release with a positive gap of at most 6 mm above the mat. Keep its 20 ms "
        "mean normal load under 5 N. Withdraw without touching the cube again. "
        f"Hold within {tolerance} degrees at under 1 degree/s for 600 ms. "
        "Open to at least 60 mm and retreat to Z>=340 mm for passive settling. "
        + (
            "Maintain the hold throughout the final 600 ms of the 6 seconds after first mat contact. "
            if planar
            else "Complete the hold within 6 seconds of first mat contact. "
        )
        + "Joint speed limits apply. Each command includes a 150 ms settling pause."
    )

    if two_axis:
        prompt += (
            " The beam also rolls about its long axis, up to 5 degrees either way. "
            f"Hold roll within {roll_limit} degrees and roll speed below 1 degree/s throughout the same 600 ms. "
            "The third camera looks along -X. Its turquoise stripe shows roll. "
        )
        if planar:
            prompt += (
                "The cube has four vertical quadrants of different densities. Its center of mass "
                "is offset along both X and Y, each by an unknown signed 1.5 to 6 mm. "
                "The offset rotates with the cube. The wide camera is on one of two mounts. "
            )
        else:
            prompt += (
                "The loose cube has two halves of different density. Its center of mass starts "
                "7 mm along one of +X, -X, +Y or -Y from the center and rotates with the cube. "
            )
        prompt += "The hand senses the world Y moment about the fingertip midpoint."
    elif offset:
        prompt += (
            " The loose cube has two solid halves of different density. Its center of mass "
            "is 7 mm to the left or right of the geometric center in its starting orientation. "
            "The offset rotates with the cube. Infer its direction during the lift."
        )
        if variant == "offset-moment":
            prompt += " The hand also senses the world Y moment about the fingertip midpoint."

    def observe(data):
        return {
            "angle_deg": round(degrees(data.joint("pivot").qpos[0]), 6),
            **({"roll_deg": round(degrees(data.joint("roll").qpos[0]), 6)} if two_axis else {}),
            "cube_mm": (1000 * data.body("cube0").xpos).round(5).tolist(),
        }

    def level_and_still(data):
        if two_axis:
            roll = data.joint("roll")
            if abs(degrees(roll.qpos[0])) > roll_limit or abs(degrees(roll.qvel[0])) >= 1:
                return False
        joint = data.joint("pivot")
        return abs(degrees(joint.qpos[0])) <= tolerance and abs(degrees(joint.qvel[0])) < 1

    return Design(
        prompt,
        "",
        {},
        [],
        observe,
        level_and_still,
        24,
        substeps=2,
        settle_ms=150,
        sensor_profile=PROFILE,
        coupled_jaws=True,
        rate_limited=True,
        cameras=cameras,
        fixture_xml=instrument(mark, mass, offset),
        start_pose=(120, -115, 200, 70),
        terminal_hold=planar,
    )


class Transfer:
    """Audit the force path every physics tick, including inside batched commands."""

    def __init__(self, t, callback=None):
        self.callback = callback
        self.cube, self.mat, self.table = (t.model.geom(s).id for s in ("cube0", "mat", "table"))
        self.block = t.data.body("cube0")
        self.beam = t.data.body("beam")
        self.roll = t.data.joint("roll") if "end" in t.design.cameras else None
        self.peak_roll = 0.0
        self.peak_dwell_roll = 0.0
        self.release_xy = None
        self.arm = t.model.geom_contype == 16
        self.wrench = np.zeros(6)
        self.window = deque([0.0] * round(0.02 / t.dt))
        self.peak = self.peak20 = self.total = self.impulse = 0.0
        self.grip_ticks = 0
        self.lifted = False
        self.release = self.landed = self.gap = None
        self.dt = t.dt
        self.dwell = 0
        self.terminal_hold = t.design.terminal_hold
        self.elapsed = None

    def relative(self):
        # The lowest corner depends on the cube's actual orientation at release.
        rot = self.beam.xmat.reshape(3, 3).T
        pos = rot @ (self.block.xpos - self.beam.xpos)
        axes = rot @ self.block.xmat.reshape(3, 3)
        gap = pos[2] - scene.MAT_TOP - scene.HALF * np.abs(axes[2]).sum()
        return pos, float(gap)

    def __call__(self, t):
        if self.callback:
            self.callback(t)
        if t.error:
            return
        if self.roll is not None:
            self.peak_roll = max(self.peak_roll, abs(degrees(self.roll.qpos[0])))
        pads = {}
        load = 0.0
        for i, c in enumerate(t.data.contact):
            a, b = c.geom
            if self.cube not in (a, b) and not (self.arm[a] or self.arm[b]):
                continue
            mj.mj_contactForce(t.model, t.data, i, self.wrench)
            force = float(self.wrench[0])
            if force < 0.001:
                continue
            other = b if a == self.cube else a
            if self.cube not in (a, b):
                t.error = t.error or "arm_collision"
            elif other in t.arm.pads:
                pads[other] = pads.get(other, 0.0) + force
            elif other == self.mat:
                load += force
            elif other != self.table or self.lifted:
                t.error = t.error or "wrong_support"
        # Include the impulse of a rejected landing, even when the fingers
        # are still closed on the first frame of mat contact.
        self.peak = max(self.peak, load)
        self.impulse += load * self.dt
        self.total += load - self.window.popleft()
        self.window.append(load)
        self.peak20 = max(self.peak20, self.total / len(self.window))
        if t.error:
            return
        grip = len(pads) == 2 and min(pads.values()) >= 0.5 and self.block.xpos[2] >= 0.1
        self.grip_ticks = self.grip_ticks + 1 if grip else 0
        if self.grip_ticks >= round(0.05 / self.dt):
            self.lifted = True
        if pads and self.release is not None:
            t.error = "recontact"
            return
        if self.lifted and not pads and self.release is None:
            self.release = t.ticks
            pos, self.gap = self.relative()
            self.release_xy = (pos[:2] * 1000).round(4).tolist()
            if not (0 < pos[0] <= 0.300 and abs(pos[1]) <= 0.035 and 0 < self.gap <= 0.006):
                t.error = "release_gap"
                return
        if load and self.landed is None:
            self.landed = t.ticks
            if self.release is None or self.release >= t.ticks:
                t.error = "supported_release"
                return
        if self.landed is None:
            return
        if self.peak20 >= 5:
            t.error = "hard_landing"
            return
        self.elapsed = t.ticks - self.landed
        # A swinging beam can spend 600 ms near level and still settle outside
        # tolerance. Check every contact above, but grade only the final window.
        if self.terminal_hold and self.elapsed <= round(6 / self.dt) - round(0.6 / self.dt):
            return
        steady = load > 0.1 and self.clear(t) and t.success() and self.relative()[0][0] > 0
        self.dwell = self.dwell + 1 if steady else 0
        if self.roll is not None:
            self.peak_dwell_roll = (
                max(self.peak_dwell_roll, abs(degrees(self.roll.qpos[0]))) if steady else 0.0
            )
        if self.elapsed >= round(6 / self.dt):
            if not self.balanced:
                t.error = "unbalanced"
            elif self.terminal_hold:
                t.finished = True

    @staticmethod
    def clear(t):
        return t.arm.tip(t.data)[2] >= 0.340 and t.data.qpos[-2:].sum() >= 0.060

    @property
    def balanced(self):
        return self.dwell >= round(0.6 / self.dt)

    def wait_for_rest(self, t):
        if self.landed is not None and self.clear(t):
            while not t.error and not self.balanced:
                t._step()

    def result(self):
        transverse = {}
        if self.terminal_hold:
            transverse["after_landing_ms"] = (
                None if self.elapsed is None else round(self.elapsed * self.dt * 1000, 4)
            )
        if self.roll is not None:
            transverse.update(
                release_xy_mm=self.release_xy,
                transverse_mm=round(float(self.relative()[0][1]) * 1000, 4),
                peak_roll_deg=round(self.peak_roll, 5),
                dwell_peak_roll_deg=round(self.peak_dwell_roll, 5),
            )
        return {
            **transverse,
            "lifted": self.lifted,
            "release_gap_mm": None if self.gap is None else round(self.gap * 1000, 4),
            "flight_ms": None
            if self.release is None or self.landed is None
            else round((self.landed - self.release) * 1000 * self.dt, 4),
            "peak_mat_n": round(self.peak, 5),
            "mat_impulse_ns": round(self.impulse, 6),
            "peak_mat_20ms_n": round(self.peak20, 5),
            "dwell_ms": round(self.dwell * 1000 * self.dt, 4),
            "position_mm": round(float(self.relative()[0][0]) * 1000, 4),
        }
