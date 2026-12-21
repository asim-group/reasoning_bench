"""Repeatable optical sensitivity tests on rendered Pendulum Dock RGB.

These settings approximate incident light from 8-bit display images. They
are synthetic tests, without a measured camera response or RAW sensor data.
"""

import io

import numpy as np
from PIL import Image

PROFILES = {
    "original": {},
    "blur": {"sigma_px": 0.65},
    "half": {"half": True},
    "bright": {"white_e": 8192},
    "dim": {"white_e": 512},
    "dim_blur": {"sigma_px": 0.65, "white_e": 512},
}
READ_E = 2.0


def _filter(pixels, weights):
    """Separable symmetric lens kernel with reflected image edges."""
    radius = len(weights) // 2
    for axis in (0, 1):
        x = pixels.swapaxes(0, axis)
        padded = np.pad(x, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
        x = sum(w * padded[i : i + len(x)] for i, w in enumerate(weights))
        pixels = x.swapaxes(0, axis)
    return pixels


def sensor(rgb, rng, *, sigma_px=0, half=False, white_e=None):
    """Perturb linear-light samples, preserving FOV and the actor's 512 px input."""
    if not sigma_px and not half and white_e is None:
        return rgb
    x = rgb.astype(np.float32) / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    if sigma_px:
        kernel = np.exp(-0.5 * (np.arange(-3, 4, dtype=np.float32) / sigma_px) ** 2)
        x = _filter(x, kernel / kernel.sum())
    if half:
        # 2x2 area integration then bilinear reconstruction on the original grid.
        h, w, c = x.shape
        x = x.reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3))
        x = _filter(x.repeat(2, 0).repeat(2, 1), (0.25, 0.5, 0.25))
    if white_e is not None:
        # Independent channel shot counts and Gaussian readout noise in electrons.
        # Gain compensation restores the same mean exposure before saturation.
        counts = rng.poisson(x * white_e) + rng.normal(0, READ_E, x.shape)
        x = np.clip(counts / white_e, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.rint(x * 255).astype(np.uint8)


MODES = ("bright", "dim", "dim-blur")


def validate(settings):
    if (
        not isinstance(settings, dict)
        or set(settings) != {"profile", "seed"}
        or settings["profile"] not in MODES
        or type(settings["seed"]) is not int
        or not 0 <= settings["seed"] < 2**32
    ):
        raise ValueError("Choose a supported camera profile and a 32-bit unsigned noise seed")


def expose(png, settings, tick, camera):
    """Match random draws across physical twins at the same time and viewpoint."""
    validate(settings)
    lens = ("top", "side").index(camera)
    rng = np.random.default_rng([settings["seed"], tick, lens])
    with Image.open(io.BytesIO(png)) as image:
        rgb = np.asarray(image.convert("RGB"))
    parameters = PROFILES[settings["profile"].replace("-", "_")]
    buffer = io.BytesIO()
    Image.fromarray(sensor(rgb, rng, **parameters)).save(buffer, format="PNG")
    return buffer.getvalue()
