"""Concealed Spring Latch. The insertion depth is observable by probing the keeper."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .core import Design
from .mechanisms import _part, _spring_latch, _stroke, _xml
from .pads import PadFeedback

# The second triplet shifts each channel by one millimetre and changes order.
_DEPTH_MM = {128: 18, 129: 24, 130: 12, 131: 13, 132: 17, 133: 23}
DAMPED_SOURCES = {seed + 16: seed for seed in _DEPTH_MM}
PAIRED_CAMERAS = ("stereo", "benchpair")
KEEPER_CAMERAS = ("workshop", *PAIRED_CAMERAS)


def stages(seed, level):
    """Public fixture type, independent of the hidden channel depths."""
    from . import comparator, double_keeper, precision_keeper

    if comparator.covered(seed, level):
        return 2

    if double_keeper.covered(seed, level) or precision_keeper.covered(seed, level):
        return 2
    if level == 1 and type(seed) is int and (seed in _DEPTH_MM or seed in DAMPED_SOURCES):
        return 1
    return 0


def covered(seed, level):
    return stages(seed, level) != 0


def cohort(seed, level):
    """Matched counterfactuals have the same visible geometry and channel clearances."""
    from . import comparator, precision_keeper

    count = stages(seed, level)
    if not count:
        raise ValueError("Expected a covered Spring Latch case")
    if count == 1:
        start, size = (144 if seed >= 144 else 128), 3
    elif comparator.covered(seed, level):
        start, size = 224, 6
    elif precision_keeper.covered(seed, level):
        start, size = 192, 9
    else:
        start, size = 160, 4
    base = seed - (seed - start) % size
    return range(base, base + size)


class PadMonitor(PadFeedback):
    """Pad kinematics and measured shear. The guard sees only the two finger boxes."""

    def __init__(self, t, mode):
        super().__init__(t.model, t.dt)
        self.mode = mode
        self.shear = np.zeros((len(self.window), 2))
        self.ids = list(self.index)
        self.sizes = t.model.geom_size[self.ids]
        self.begin(t)

    def description(self):
        description = (
            " Fixture dimensions in mm. Cap top at rest Z 85, stroke 27, cover top Z 75,"
            " clear slot X from -21 to +21. tip_mm is the midpoint between pads."
            " When upright the lowest rubber is 9.5 mm below the tip."
            " pads reports both pads' combined outer bounds in world coordinates,"
            " measured tip displacement and the last command's peak normal load."
            " In pad_history, opposition_y_n gives the left and right forces resisting +Y"
            " averaged over the last 100 ms. Zero can also mean no contact."
        )
        if self.mode in ("guard", "force"):
            description += (
                " The pad guard interrupts downward motion below Z 60 or a downward or"
                " outward approach below Z 78 with either pad outside X ±20.75."
                " It holds the measured joint angles, cancels the rest of the batch and"
                " reports the interruption. The interrupted action consumes one command."
            )
        if self.mode == "force":
            description += (
                " Starting below Z 95 at the lowest pad, the guard slows the same joint"
                " path to target 8 mm/s maximum tip descent using the initial Jacobian."
                " It can extend the duration to 10 seconds."
                " The guard also holds after the summed fingertip normal load reaches 14 N"
                " for 4 ms during a command. It rearms below 14 N. The hand can still"
                " overshoot. An interruption marked load reports the pad bounds at the"
                " end of settling. The stop alone does not identify a surface."
            )
        return description

    def descent_steps(self, t, path):
        """Lengthen a low approach using the current tip Jacobian and the given path."""
        if self.mode != "force" or self.previous[0] >= 95:
            return 0
        jac = np.empty((3, t.model.nv))
        mj.mj_jac(t.model, t.data, jac, None, t.arm.tip(t.data), t.arm.hand)
        dz = np.diff(path[:, :7], axis=0) @ jac[2, t.arm.velocities]
        # Each path interval is 10 ms. The projection is local to the start.
        return min(1000, int(np.ceil(len(dz) * max(0.0, -min(dz)) / 0.00008)))

    def bounds(self, t):
        d = t.data
        half = np.abs(d.geom_xmat[self.ids].reshape(2, 3, 3)) @ self.sizes[..., None]
        center = d.geom_xpos[self.ids]
        low = (center - half[..., 0]).min(axis=0)
        high = (center + half[..., 0]).max(axis=0)
        return 1000 * low, 1000 * high

    def begin(self, t):
        self.interruption = None
        self.peak = 0.0
        self.initial = t.arm.tip(t.data).copy()
        low, high = self.bounds(t)
        self.previous = low[2], max(-low[0], high[0])
        self.loaded_seconds = 0.0
        self.armed = not self.count or self.current[:, 0].sum() < 14

    def stop(self, t):
        if self.mode not in ("guard", "force"):
            return False
        low, high = self.bounds(t)
        z, outer = low[2], max(-low[0], high[0])
        # Ignore servo jitter slower than 2 mm/s. These are the last sampled
        # poses, so this interlock cannot guarantee avoidance of an impact.
        down = self.previous[0] - z > 2 * self.dt
        outward = outer - self.previous[1] > 2 * self.dt
        self.previous = z, outer
        if down and z < 60:
            self.interruption = "travel"
        elif z < 78 and outer > 20.75 and (down or outward):
            self.interruption = "cover"
        elif self.mode == "force":
            if self.current[:, 0].sum() < 14:
                self.armed = True
                self.loaded_seconds = 0.0
            elif self.armed:
                self.loaded_seconds += self.dt
                if self.loaded_seconds >= 0.004:
                    self.interruption = "load"
        return self.interruption is not None

    def readings(self, t):
        low, high = self.bounds(t)
        return {
            "min_xyz_mm": low.round(2).tolist(),
            "max_xyz_mm": high.round(2).tolist(),
            "tip_delta_mm": ((t.arm.tip(t.data) - self.initial) * 1000).round(2).tolist(),
            "peak_n": round(float(self.peak), 1),
            "interruption": self.interruption,
        }

    def begin_step(self):
        super().begin_step()
        self.shear[self.slot] = 0

    def contact(self, contact, wrench):
        super().contact(contact, wrench)
        for geom, sign in zip(contact.geom, (1, -1), strict=True):
            pad = self.index.get(geom)
            if pad is not None:
                self.shear[self.slot, pad] += sign * (
                    wrench[:3] @ contact.frame.reshape(3, 3)[:, 1]
                )

    def finish_command(self):
        super().finish_command()
        count = min(self.count, len(self.window))
        mean = self.shear[:count].mean(axis=0) if count else np.zeros(2)
        self.history[-1]["opposition_y_n"] = mean.round(1).tolist()


def build(seed, level):
    count = stages(seed, level)
    if count == 2:
        from . import comparator, double_keeper, precision_keeper

        if comparator.covered(seed, level):
            return comparator.build(seed, level)

        if precision_keeper.covered(seed, level):
            return precision_keeper.build(seed, level)
        return double_keeper.build(seed, level)
    if not count:
        raise ValueError(
            "Covered Spring Latch requires level 1 and seeds 128–133, 144–149, 160–183, 192–209 or 224–235"
        )
    depth = _DEPTH_MM[DAMPED_SOURCES.get(seed, seed)]
    inner = ET.Element("body", name="internal_keepers")
    base = _spring_latch(None, level, fixed=(1, depth), inner=inner)
    root = ET.fromstring(base.world)
    if seed in DAMPED_SOURCES:
        # A 90 g plunger on a 340 N/m spring has critical damping of
        # 2 sqrt(m k) = 11.06 N s/m. Use a near-critical return and the
        # workbench contact response at the two compliant travel limits.
        root.find(".//joint[@name='spring_A']").attrib.update(
            damping="11", solreflimit=".004 1", solimplimit=".99 .999 .0004"
        )
    # The roof clears the ears by 1 mm at rest. The internal lips still
    # collide, but do not disclose the gap through shadows or reflections.
    for sign in (-1, 1):
        x = sign * 37
        _part(root, "slate", (x, 0, 72), (16, 66, 2))
        _part(root, "steel", (x, 0, 74.5), (15, 65, 0.5))
        for side in (-1, 1):
            _part(root, "steel", (x, side * 67, 41), (16, 1, 29))
            _part(root, "steel", (sign * 48, side * 9.5, 41), (5, 9.5, 29))
            _part(
                root, "brass", (sign * 45, side * 58, 75.2), (2, 0.2), shape="cylinder", visual=True
            )

    # Only the privileged reachability check receives the slot-center height.
    z = 94.5 - depth
    witness = _stroke((0, 0, 108), (0, 0, z, 660), (0, 40, z, 780))
    return Design(
        prompt=(
            "Seat the covered spring latch under the teal rear keeper. Press the rubber cap "
            "at (0, 0) mm, slide toward +Y and release with the carriage at 40 ± 4 mm. "
            "The 10 mm thick steel ears must enter a 16 mm high channel. Its center "
            "requires 11–25 mm of depression. The ears reach the lip after 9 mm of travel. "
            "Finish with the hand clear."
        ),
        world=_xml(root) + _xml(inner),
        skills={"approach": [witness[0]]},
        reference=["seat"],
        reference_skills={"seat": witness},
        observe=lambda data: {},
        grade=base.grade,
        budget=12,
        cameras={"top": {"pos": "0 0 .75", "xyaxes": "1 0 0 0 1 0", "fovy": "27"}},
        concealed_bodies=("internal_keepers",),
    )
