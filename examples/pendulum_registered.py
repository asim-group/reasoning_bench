r"""Register the side view before using the frozen adaptive Pendulum Dock controller.

    reasoning-bench run --task pendulum-dock --interface servo --level 3 \
        --camera-only --seeds 0 1 --max-calls 8 \
        --policy examples/pendulum_registered.py:Policy

The lens must face the ruler with its original roll and field of view. Small
translations along all three camera axes change the location and scale of
the visible ticks. The ruler and the red band share a depth plane, so the
same correction applies to the marker. Illumination and pad calibration
remain those of pendulum_adaptive.py.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import pendulum_adaptive as adaptive
else:
    adaptive = SimpleNamespace(**run_path(str(Path(__file__).with_name("pendulum_adaptive.py"))))

# Nominal pixels/mm at the front of the printed scale, 855.96 mm from
# the lens. The top of the printed ticks projects to row 345.5.
PITCH = 256 / np.tan(np.deg2rad(31.5 / 2)) / 855.96
RULER_TOP = 345.5


def _fit_ticks(strip, marks, expected, radius):
    """Fit the ruler origin and spacing using the darkness centroid at each tick."""
    contrast = np.maximum(np.percentile(strip[80:430], 90) - strip - 5, 0)
    cols = np.arange(512) + 0.5
    weights = (np.abs(cols[None, :] - expected[:, None]) < radius) * contrast
    strength = weights.sum(axis=1)
    good = (strength > 50) & (strength < 260)
    if good.sum() < len(marks) * 0.6:
        raise ValueError("Missing Pendulum Dock ruler ticks")

    observed = weights[good] @ cols / strength[good]
    x = marks[good]
    scale, origin = np.polyfit(x, observed, 1)
    keep = np.abs(observed - (x * scale + origin)) < 0.25
    if keep.sum() < len(marks) * 0.6:
        raise ValueError("Inconsistent Pendulum Dock ruler spacing")
    return np.polyfit(x[keep], observed[keep], 1)


def register(rgb):
    """Return horizontal and vertical displacement in pixels and relative scale."""
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Use the 512 x 512 Pendulum Dock side camera")
    gray = rgb[334:374].mean(axis=-1)
    profile = np.median(gray[:, 80:424], axis=-1)
    # Locate the dark-to-light transition at the top edge of the ruler.
    dark = profile < (profile.min() + profile.max()) / 2
    crossing = ~dark[5:19] & dark[4:18]
    gradient = profile[5:19] - profile[4:18]
    if not crossing.any():
        raise ValueError("Missing Pendulum Dock ruler edge")
    edge = 5 + np.argmax(np.where(crossing, gradient, 0))
    lines = np.arange(edge - 2, edge + 3)
    weights = np.maximum(profile[lines] - profile[lines - 1], 0)
    if weights.sum() < 45:
        raise ValueError("Insufficient contrast at the Pendulum Dock ruler edge")
    dy = float((weights * lines).sum() / weights.sum() + 334 - RULER_TOP)
    offset = round(dy) - 334

    # Only the 50 mm divisions reach this lower strip. These long ticks
    # resolve shifts larger than half a minor division. Ignore the region
    # where the movable turquoise target can cover a printed mark.
    major = np.array([-150, -100, -50, 0, 50, 150])
    coarse = gray[355 + offset : 358 + offset].mean(axis=0)
    slope, origin = _fit_ticks(coarse, major, 256 + major * PITCH, 8)
    ticks = np.r_[np.arange(-175, 51, 5), np.arange(120, 176, 5)]
    fine = gray[346 + offset : 349 + offset].mean(axis=0)
    scale, x0 = _fit_ticks(fine, ticks, origin + ticks * slope, 2.3)
    dx, zoom = float(x0 - 256), float(scale / PITCH)
    # Suppress subpixel rounding noise for an already-aligned view.
    if abs(dx - round(dx)) < 0.018:
        dx = round(dx)
    if abs(dy - round(dy)) < 0.08:
        dy = round(dy)
    if abs(zoom - 1) < 0.00025:
        zoom = 1.0
    return dx, dy, zoom


def rectify(rgb, dx, dy, zoom):
    """Bilinearly resample the observed colors about the ruler origin."""
    if (dx, dy, zoom) == (0, 0, 1):
        return rgb
    pixels = np.arange(512) + 0.5
    x = 256 + (pixels - 256) * zoom + dx - 0.5
    y = RULER_TOP + (pixels - RULER_TOP) * zoom + dy - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    a = (x - x0)[None, :, None]
    b = (y - y0)[:, None, None]
    cols = rgb[:, x0.clip(0, 511)] * (1 - a) + rgb[:, (x0 + 1).clip(0, 511)] * a
    return cols[y0.clip(0, 511)] * (1 - b) + cols[(y0 + 1).clip(0, 511)] * b


class Policy(adaptive.Policy):
    """Change only the optical registration of the post-probe image."""

    def reset(self):
        super().reset()
        self.registration = None

    def act(self, obs):
        if self.index == 3:
            frame = obs.get("rgb_side")
            self.registration = register(frame)
            obs = {**obs, "rgb_side": rectify(frame, *self.registration)}
        return super().act(obs)


class Visual(Policy):
    """Use only the instruction and registered images for short-period braking.

    A single probe can give the same deflection on either side of the
    short-period response peak. Travel to 6 mm short of the target and
    read the marker again there. This second deflection determines both
    braking time and a small endpoint correction, with no pad readings.

    The long-period branch keeps the original one-image timing curve.
    The second-image gains were calibrated on short-period development
    cases at 85 and 105 mm. Other distances are extrapolations.
    """

    def reset(self):
        super().reset()
        self.brake_lead = None
        self.brake_registration = None

    def act(self, obs):
        if self.index == 3:
            frame = obs.get("rgb_side")
            self.registration = register(frame)
            image = rectify(frame, *self.registration)
            # Use the same probe feature and branch boundary as the
            # adaptive actor. The short branch does not estimate ballast.
            r, g, _ = image[305:341, 120:210].astype(float).transpose(2, 0, 1)
            weights = (r - g).clip(0)
            if weights.sum() < 1000:
                raise ValueError("Missing colored pendulum marker")
            x = np.arange(120, 210) + 0.5
            scale = 2 * 856 * np.tan(np.deg2rad(31.5) / 2) / 512
            self.lead_mm = float(((x - 256) * weights).sum() / weights.sum() * scale + 87.89)
            if self.lead_mm <= 7:
                return adaptive.Policy.act(self, {"rgb_side": image})
            self.short = True
            self.path.append(adaptive.dock.stroke(self.goal - 6, 690))
            self.index += 1
            return self.path[-1].copy()
        if self.index == 4 and self.short:
            frame = obs.get("rgb_side")
            self.brake_registration = register(frame)
            image = rectify(frame, *self.brake_registration)
            r, g, _ = image[309:341].astype(float).transpose(2, 0, 1)
            scale = 2 * 856 * np.tan(np.deg2rad(31.5) / 2) / 512
            distance = (np.arange(512) + 0.5 - 256) * scale - (self.goal - 6)
            weights = (r - g).clip(0) * (abs(distance) < 25)
            if weights.sum() < 1000:
                raise ValueError("Missing second pendulum marker")
            self.brake_lead = float((distance * weights).sum() / weights.sum())
            # The longer traverse changes the swing phase for the same
            # load. Correct that component before choosing the last pulse.
            lead = self.brake_lead + 0.025 * (self.goal - 85)
            correction = float(np.clip(1.15 - 0.65 * lead, -0.5, 1.9))
            end = 10 * round(float(np.clip(184 - 11 * lead, 150, 210)) / 10)
            target = self.goal + correction
            self.branch = (690, 6 + correction, end)
            self.path.extend(
                [
                    adaptive.dock.stroke(target, end),
                    adaptive.dock.stroke(target, 240, 54, True),
                ]
            )
        return super().act(obs)
