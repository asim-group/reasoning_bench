r"""Direct paired SO-101 control using one calibrated perspective RGB camera.

    reasoning-bench run --task four-marbles --maze stagger --robot so101 \
        --track servo --camera-only --camera perspective --union-deck \
        --ball paired --seeds 0 --policy examples/four_perspective.py:Policy

The first image supplies the socket pattern. Track the moving tray from
its fasteners and the measured tilt, then reuse the existing overhead
ball tracker and paired motor increments. The fixed camera calibration,
bolt spacing and object heights are specific to this fixture.
"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
from PIL import Image

if __package__:
    from examples import four_shallow as shallow
else:
    shallow = SimpleNamespace(**run_path(str(Path(__file__).with_name("four_shallow.py"))))

stagger = shallow.interior
base = stagger.rail.base
FOCAL = 320 / np.tan(np.deg2rad(32.5) / 2)
K = np.array([[FOCAL, 0, 320], [0, FOCAL, 320], [0, 0, 1]])
ANGLE = np.arctan2(269, 720)
C, S = np.cos(ANGLE), np.sin(ANGLE)
CAM = np.array([[1.0, 0, 0], [0, -C, -S], [0, S, -C]])
CORNERS = np.array([[-113.5, 113.5], [113.5, 113.5], [-113.5, -113.5], [113.5, -113.5]])
PIX = 0.335 * 1000 / 640


def directions(proprio):
    """Predict corner search windows from the camera calibration and measured tilt."""
    h, roll, pitch = proprio[2:5]
    cr, cp = np.cos([roll, pitch])
    sr, sp = np.sin([roll, pitch])
    rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    axes = CAM @ rx @ ry
    center = CAM @ np.array([0, 265, h * 1000 - 750]) + axes[:, 2] * 13.7
    predicted = (CORNERS @ axes[:, :2].T + center) @ K.T
    return axes, predicted[:, :2] / predicted[:, 2:]


def caps(rgb, expected):
    """Look for small brass clusters surrounded by dark blue rail metal."""
    result = []
    for u, v in expected.round().astype(int):
        crop = rgb[v - 17 : v + 17, u - 17 : u + 17]
        if crop.shape != (34, 34, 3):
            result.append([np.nan, np.nan])
            continue
        r, g, b = crop[:, :, :3].astype(np.int16).transpose(2, 0, 1)
        brass = (r > 94) & (g > 52) & (r - b > 42) & (g - b > 16) & (g > r * 0.46)
        slate = (r < 165) & (b > r + 6)
        y, x = np.nonzero(brass[5:-5, 5:-5])
        x += 5
        y += 5
        ok = (
            np.sum(
                [
                    slate[y + dy, x + dx]
                    for dy, dx in (
                        (4, 0),
                        (-4, 0),
                        (0, 4),
                        (0, -4),
                        (-3, -3),
                        (-3, 3),
                        (3, -3),
                        (3, 3),
                    )
                ],
                axis=0,
            )
            >= 4
        )
        if ok.sum() >= 4:
            full = (x - x[ok].mean()) ** 2 + (y - y[ok].mean()) ** 2 < 3.6**2
            if full.sum() >= 4:
                result.append([u - 16.5 + x[full].mean(), v - 16.5 + y[full].mean()])
                continue
        result.append([np.nan, np.nan])
    return np.array(result)


def planes(rgb, proprio):
    """Return a homography for each plane parallel to the tray, in millimetres.

    The wrist tilt fixes the normal. Intersect the rays through the
    visible fasteners with a unit-depth plane along that normal, then
    fit scale, yaw and translation using the 227 mm bolt pattern. Two
    visible bolt heads suffice in this constrained camera model.
    """
    axes, expected = directions(proprio)
    detected = caps(rgb, expected)
    good = np.isfinite(detected[:, 0])
    if good.sum() < 2:
        raise ValueError("Missing corners")
    pixels = detected[good]
    rays = np.column_stack(((pixels - 320) / FOCAL, np.ones(len(pixels))))
    native = rays @ axes
    target = native[:, :2] / -native[:, 2:]
    xy = CORNERS[good]
    flat = xy - xy.mean(0)
    proj = target - target.mean(0)
    dot = np.sum(flat * proj)
    cross = np.sum(flat[:, 0] * proj[:, 1] - flat[:, 1] * proj[:, 0])
    size = np.hypot(dot, cross)
    if size < 1e-8:
        raise ValueError("Degenerate corner projection")
    rotation = np.array([[dot, -cross], [cross, dot]]) / size
    distance = np.sum(flat**2) / size
    origin = distance * target.mean(0) - rotation @ xy.mean(0)
    normal = axes[:, 2]
    frame = axes[:, :2] @ rotation

    def at(z):
        pos = axes[:, :2] @ origin + normal * (z - 13.7 - distance)
        return K @ np.column_stack((frame, pos))

    return at


def pockets(rgb, proprio):
    """Return socket centers in metres and the median visible radius in mm."""
    m = np.linalg.inv(planes(rgb, proprio)(0))
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((g - r > 16) & (b - r > 13) & (g > 58) & (b - g < 10))
    p = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x)))) @ m.T
    p = p[:, :2] / p[:, 2:]
    p = p[np.max(np.abs(p), axis=1) < 105]
    out = []
    radii = []
    for a, b in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
        near = p[(p[:, 0] * a > 11) & (p[:, 1] * b > 11)]
        if len(near) < 80:
            raise ValueError("Missing pocket")
        center = near.mean(0)
        out.append(center)
        radii.append(np.quantile(np.linalg.norm(near - center, axis=1), 0.90))
    return np.array(out) * 0.001, float(np.median(radii))


def rectify(rgb, proprio):
    """Resample the camera image in the plane through the rolling ball centers."""
    m = planes(rgb, proprio)(6)
    roll, pitch = proprio[3:5]
    # The overhead detector adds a small tilt correction for the bolt plane.
    # Undo it here because this homography already uses the 6 mm ball height.
    src = np.array(
        [[PIX, 0, -320 * PIX + 7.5 * pitch], [0, -PIX, 320 * PIX - 7.5 * roll], [0, 0, 1]]
    )
    h = m @ src
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    # Exclude bronze rim pixels that would bias the orange centroid.
    clean = rgb.copy()
    clean[(r - g < 0.54 * (r - b)) & (r - g > 30)] = 0
    img = Image.fromarray(clean)
    warp = img.transform(
        (640, 640),
        Image.Transform.PERSPECTIVE,
        (h / h[2, 2]).ravel()[:8],
        Image.Resampling.BILINEAR,
    )
    return np.asarray(warp)


def square(rgb):
    return np.array([320, 320]), np.diag([PIX * 0.001, -PIX * 0.001])


class Policy(shallow.Policy):
    """Select the more cautious carry and release gains for visibly wide sockets."""

    projection = staticmethod(square)

    def reset(self):
        super().reset()
        self.wide = False

    def steer(self, rgb, proprio):
        if self.wide:
            return super().steer(rgb, proprio)
        return stagger.Unwedge.steer(self, rgb, proprio)

    def act(self, obs):
        rgb = obs.get("rgb")
        proprio = obs.get("proprio")
        previous = obs.get("robot", {}).get("target_rad")
        if (
            np.shape(rgb) != (640, 640, 3)
            or np.shape(previous) != (10,)
            or np.shape(proprio) != (7,)
        ):
            raise ValueError(
                "Use SO-101 Four Marbles with --track servo --camera-only --camera perspective"
            )
        try:
            if self.step == 0:
                self.goal, radius = pockets(rgb, proprio)
                self.wide = radius > 10.0
                self.step = 1
                q = base.servo.pickup(0)
                return [1.0, 1.0, *np.clip(q - np.asarray(previous), -0.05, 0.05).tolist()]
            if self.step >= 29:
                obs = dict(obs, rgb=rectify(rgb, proprio))
        except (ValueError, np.linalg.LinAlgError):
            return "stop"
        return super().act(obs)
