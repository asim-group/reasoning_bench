"""Estimate a loaded pendulum from the public 25 Hz needle readings."""

import numpy as np

# Fixed public properties of the workshop yoke in the robot mount. The
# inertia is about the pivot, including the parallel-axis contribution.
YOKE_INERTIA = 0.001876204  # kg m²
YOKE_MOMENT = 0.004367998  # kg m
SAMPLE = 0.040
STEP = 0.002


def _equations(mm, trace, trim):
    """Integrate the angular equation twice to avoid differentiating rounded angles.

    For a load that stays on the mat, I θ'' + b θ' = g (M cos θ − K sin θ).
    M is the horizontal mass moment at level, K the downward mass moment.
    Fit only free motion before the weight reaches the opposite stop.
    """
    end = next((i for i, a in enumerate(trace) if a > 16.5), len(trace))
    if end < 3:
        return np.empty((0, 5))

    # The initial impact starts one integration step before the sampling
    # clock. Back out its approximate speed using the first two readings.
    rise = trace[0] + 18
    speed = (rise - (trace[1] - trace[0] - rise) / 2) / (SAMPLE + STEP)
    angle = np.radians([-18 + STEP * speed, *trace[:end]])

    # Trapezoidal quadrature with the leading endpoint correction. Constant
    # and linear terms are projected out below along with the release speed.
    k = np.arange(len(angle), dtype=float)
    trig = np.array([np.sin(angle), np.cos(angle)])
    integral = SAMPLE * (angle.cumsum() - angle / 2 - np.gradient(angle, edge_order=2) / 12)
    sine, cosine = SAMPLE**2 * (trig.cumsum(axis=1) * k - (trig * k).cumsum(axis=1) + trig / 12)

    d = mm / 1000
    height = 0.0335
    cube = height**2 + 0.05**2 / 6
    inertia = (
        0.35 * (0.60**2 + 0.015**2) / 12
        + YOKE_INERTIA
        + 2e-6
        + 0.10 * (0.24**2 + cube)
        + 0.04 * trim**2
    )
    fixed = inertia * angle + 9.81 * ((YOKE_MOMENT - 0.10 * height) * sine + 0.024 * cosine)
    mass = (d**2 + cube) * angle - 9.81 * (height * sine + d * cosine)
    bias = -9.81 * 0.04 * cosine
    damping = integral + STEP / 2 * angle  # implicit damping in the velocity update
    pendulum = (0.06**2 + 0.025**2 / 2) * angle + 9.81 * 0.06 * sine
    system = np.column_stack([mass, bias, damping, pendulum, fixed])
    initial = np.column_stack([k, np.ones_like(k)])
    # The extrapolated first row is less reliable than a measured sample.
    system[0] *= 0.3
    initial[0] *= 0.3
    return system - initial @ np.linalg.lstsq(initial, system, rcond=None)[0]


def _identify(level, measurements):
    """Share the physical parameters across experiments with the same weight."""
    nominal = np.array([0.27, 0.0, 0.06, 0.45])
    params = nominal.copy()
    active = {2: [0], 3: [0, 2, 3], 4: [0, 1, 2, 3]}[level]
    # The 0.01° readout has about 0.003° RMS quantization noise. With
    # ~0.03 kg m² of inertia this gives ~1.5e-6 in the integrated residual.
    noise = 1.5e-6
    prior = np.diag(noise / np.array([1.0, 0.08, 0.015, 0.05]))
    for iteration in range(4):
        # Infer the side from the traces before using the documented 45–74 mm
        # offset range. Recompute the squared trim term in the inertia.
        if iteration and level == 4:
            nominal[1] = np.sign(params[1]) * 0.060
            prior[1, 1] = noise / 0.009
        equations = np.vstack([_equations(mm, trace, params[1]) for mm, trace in measurements])
        design = np.vstack([equations[:, :-1], prior])
        target = np.concatenate([-equations[:, -1], prior @ nominal])
        params[active] += np.linalg.lstsq(design[:, active], target - design @ params, rcond=None)[
            0
        ]
        params = np.clip(params, [0.05, -0.08, 0.045, 0.36], [0.41, 0.08, 0.095, 0.57])
    return params[:2]


class BalancePolicy:
    """One instance per episode. No access to the seed, simulator or case layout."""

    def __init__(self):
        self.measurements = []
        self.cube = -1

    def act(self, obs):
        trace = obs["needle_deg"]
        # Close pairs retain the level 4 dynamics, observations and budget.
        level = 4 if obs["level"] == 5 else obs["level"]
        if level == 1:
            # At 80 mm only the heaviest weight lifts the beam appreciably.
            if trace and trace[5] > -16:
                return f"place {self.cube} 80"
            self.cube += 1
            return f"probe {self.cube} 80" if self.cube < 2 else "place 2 80"

        if trace:
            self.measurements.append((self.distance, trace))
        if len(self.measurements) < 3:
            self.distance = 90 if level == 2 else 110
            return f"probe {len(self.measurements)} {self.distance}"

        # Rank the rise at 240 ms, before a heavy load can hit the far stop.
        cube = max(range(3), key=lambda i: self.measurements[i][1][5])
        # Larger lever arms help separate a constant bias from the load
        # moment and reveal damping as the beam moves faster.
        extra = {2: (), 3: (150,), 4: (140, 170, 200)}[level]
        repeats = self.measurements[3:]
        if len(repeats) < len(extra):
            self.distance = extra[len(repeats)]
            return f"probe {cube} {self.distance}"
        mass, trim_x = _identify(level, [self.measurements[cube], *repeats])
        moment = 0.1 * obs["final_reference_mm"] - 40 * trim_x
        mm = min(250, max(50, round(moment / mass)))
        return f"place {cube} {mm}"
