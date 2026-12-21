"""Camera-only Balance level 4 control. Public inputs are RGB and reference distance.

Diagnostic baseline for the fixed 640x640 orthographic scale camera. The four
linear coefficients come from least squares on the 20 level 4 development
episodes using nominal torque-balance placement labels. No test cases were
used for calibration. This policy has no access to the robot or scene state.
"""

import numpy as np


def needle_deg(rgb):
    """Fit the red stem through the calibrated pivot, correcting for foreshortening."""
    if rgb.shape != (640, 640, 3):
        raise ValueError("Expected the 640x640 scale camera")
    red, green, blue = rgb[123:229, 267:373].astype(float).transpose(2, 0, 1)
    contrast = (red - np.maximum(green, blue)).clip(0, 200)
    row, col = np.nonzero((red >= 90) & (contrast > 60))
    origin_y = 319.5 - 640 / 0.68 * (0.6 * 0.892 - 0.8 * 0.56)
    rise = origin_y - 123 - row
    shaft = (rise > 16) & (rise < 74)
    if np.count_nonzero(shaft) < 28:
        raise ValueError("Too little of the red needle is visible")
    weight = contrast[row, col][shaft]
    x = (col + 267 - 319.5)[shaft]
    h = rise[shaft]
    slope = np.sum(weight * h * x) / np.sum(weight * h**2)
    return float(np.degrees(np.arctan(0.8 * slope)))


class Policy:
    """Rank the first three excursions, then estimate the response to a longer lever."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.angles = []
        self.pending = False

    def act(self, obs):
        if self.pending:
            self.angles.append(needle_deg(obs["rgb"]))
        self.pending = True
        if len(self.angles) < 3:
            return f"probe {len(self.angles)} 110"
        cube = int(np.argmax(self.angles[:3]))
        if len(self.angles) == 3:
            return f"probe {cube} 180"
        a, b = self.angles[cube], self.angles[-1]
        mm = 14.45178546 - 6.40794928 * a + 2.56639037 * b
        mm += 0.33916241 * (obs["final_reference_mm"] - 200)
        return f"place {cube} {max(50, min(250, round(mm)))}"


def _forecast(parameters):
    """Simulate a pendulum with a gripped load released from the left stop.

    These are the four lever lengths used by Dynamic. Fixed yoke terms match
    balance.predict. Impact speeds came from fitting the development releases
    at each length. The 320 ms exposure follows the first 2 ms contact step.
    """
    mass, trim, pendulum, viscous = np.moveaxis(parameters, -1, 0)[..., None]
    lever = np.array([0.110, 0.180, 0.090, 0.220])
    impact = np.array([0.08787, 0.09113, 0.08618, 0.09194])
    impact = impact + (mass - 0.273) * np.array([0.015, 0.026, 0.018, 0.030])
    height = 0.0335
    cube = height**2 + 0.05**2 / 6
    inertia = (
        0.35 * (0.60**2 + 0.015**2) / 12
        + 0.001876204
        + 0.04 * trim**2
        + 2e-6
        + 0.1 * (0.24**2 + cube)
        + (0.06**2 + 0.025**2 / 2) * pendulum
        + mass * (lever**2 + cube)
    )
    horizontal = mass * lever - 0.024 + 0.04 * trim
    vertical = 0.06 * pendulum + 0.004367998 - (0.1 + mass) * height
    angle = np.radians(-18.003)
    speed = impact * mass * lever / inertia
    gain = 0.002 * 9.81 / inertia
    decay = 1 / (1 + 0.002 * viscous / inertia)
    for _ in range(161):
        torque = horizontal * np.cos(angle) - vertical * np.sin(angle)
        speed = (speed + gain * torque) * decay
        angle = angle + 0.002 * speed
    return np.degrees(angle)


def identify(angles):
    """Regularized least squares for two competing hypotheses about the hidden trim."""
    prior = np.array([[0.2665, -0.0595, 0.465, 0.069], [0.2665, 0.0595, 0.465, 0.069]])
    scale = np.array([0.020, 0.009, 0.043, 0.010])
    params = prior.copy()
    sigma = 0.025
    for _ in range(7):
        prediction = _forecast(params)
        perturbed = _forecast(params[:, None, :] + np.diag(scale * 1e-3))
        jacobian = (perturbed - prediction[:, None, :]) / 1e-3
        lhs = jacobian @ jacobian.transpose(0, 2, 1) + sigma**2 * np.eye(4)
        rhs = np.einsum("ijk,ik->ij", jacobian, angles - prediction)
        rhs += sigma**2 * (prior - params) / scale
        params += np.linalg.solve(lhs, rhs[..., None])[..., 0] * scale
    losses = np.sum(((params - prior) / scale) ** 2, axis=1)
    losses += np.sum(((angles - _forecast(params)) / sigma) ** 2, axis=1)
    return params[np.argmin(losses)]


class Dynamic:
    """Use six camera exposures to infer mass, hidden trim and damping."""

    def __init__(self):
        self.reset()

    read = staticmethod(needle_deg)

    def reset(self):
        self.angles = []
        self.calibration = None

    def act(self, obs):
        reading = self.read(obs["rgb"])
        if self.calibration is None:
            if not -19.0 < reading < -17.0:
                raise ValueError("The initial needle must be at the left stop")
            self.calibration = -18.0 / reading
        else:
            self.angles.append(self.calibration * reading)
        if len(self.angles) < 3:
            return f"probe {len(self.angles)} 110"
        cube = int(np.argmax(self.angles[:3]))
        extra = (180, 90, 220)
        if len(self.angles) < 6:
            return f"probe {cube} {extra[len(self.angles) - 3]}"
        angles = np.array([self.angles[cube], *self.angles[3:]])
        mass, trim, _, _ = identify(angles)
        distance = (0.1 * obs["final_reference_mm"] - 40 * trim) / mass
        return f"place {cube} {max(50, min(250, round(distance)))}"


def lens_deg(rgb):
    """Fixed perspective mount looking at (0,0.05,0.15), red shaft in the y=.142 plane."""
    distance = np.hypot(1.08, 0.47)
    up = np.array([0.47, 1.08]) / distance
    red, green, blue = rgb[165:267, 270:370].astype(float).transpose(2, 0, 1)
    contrast = (red - np.maximum(green, blue)).clip(0, 200)
    row, col = np.nonzero((red >= 90) & (contrast > 60))
    focal = 640 * distance / 0.756
    pivot = np.array([1.172, -0.44])
    ratio = (pivot @ up) / (pivot @ [up[1], -up[0]])
    h = 319.5 - focal * ratio - 165 - row
    shaft = (h > 14) & (h < 78)
    if np.count_nonzero(shaft) < 28:
        raise ValueError("Too little of the red needle is visible")
    weight = contrast[row, col][shaft]
    x = (col + 270 - 319.5)[shaft]
    h = h[shaft]
    factor = up[1] + ratio * up[0]
    slope = np.sum(weight * h * x) / np.sum(weight * h**2)
    return float(np.degrees(np.arctan(factor * slope)))


class Perspective(Dynamic):
    """Use the wrist-visible perspective camera (--renderer cycles-lens)."""

    read = staticmethod(lens_deg)
