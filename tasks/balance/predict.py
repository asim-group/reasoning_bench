"""Estimate a loaded pendulum from the public 25 Hz needle readings."""

import numpy as np

# Fixed public properties of the workshop yoke in the robot mount. The
# inertia is about the pivot, including the parallel-axis contribution.
YOKE_INERTIA = 0.001876204  # kg m²
YOKE_MOMENT = 0.004367998  # kg m


def _response(params, distance, seconds):
    """Small-angle step response before the beam reaches a rubber stop (SI units)."""
    mass, trim_x, damping, pendulum = params
    height = 0.0335
    cube_inertia = height**2 + 0.05**2 / 6
    inertia = (
        0.35 * (0.60**2 + 0.015**2) / 12
        + YOKE_INERTIA
        + pendulum * (0.06**2 + 0.025**2 / 2)
        + 0.04 * trim_x**2
        + 2e-6
        + 0.10 * (0.24**2 + cube_inertia)
        + mass * (distance**2 + cube_inertia)
    )
    torque = 9.81 * (mass * distance + 0.04 * trim_x - 0.10 * 0.24)
    stiffness = 9.81 * (0.06 * pendulum + YOKE_MOMENT - height * (mass + 0.10))
    decay = damping / (2 * inertia)
    frequency = np.sqrt(stiffness / inertia - decay**2 + 0j)
    transient = (
        np.exp(-decay * seconds)
        * (np.cos(frequency * seconds) + decay * np.sin(frequency * seconds) / frequency).real
    )
    # Before contact the loading brake carries only the reference and trim.
    # The impact also gives the beam an unknown initial angular velocity.
    initial = 9.81 * (0.04 * trim_x - 0.10 * 0.24) / (500 + stiffness)
    position = initial * transient + torque / stiffness * (1 - transient)
    impulse = np.exp(-decay * seconds) * (np.sin(frequency * seconds) / frequency).real
    return np.degrees(position), impulse


def _identify(level, measurements):
    # Estimate the mass of one cube across placements. The damper and pendulum
    # are weakly identifiable over short windows, so regularize to nominal values.
    samples = [
        (mm / 1000, i * 0.04 + 0.001, angle)
        for mm, trace in measurements
        for i, angle in enumerate(trace[:7], 1)
        if abs(angle) < 11
    ]
    distance, time, observed = np.asarray(samples).T
    params = np.array([0.27, 0.0, 0.06, 0.45])
    active = {2: [0], 3: [0, 2, 3], 4: [0, 1, 2, 3]}[level]

    def residual(p):
        response, impulse = _response(p, distance, time)
        error = response - observed
        # Fit a separate release velocity for each drop by least squares.
        # Its time dependence differs from that of a constant load torque.
        for lever in np.unique(distance):
            mask = distance == lever
            basis = impulse[mask]
            error[mask] -= basis * (basis @ error[mask]) / (basis @ basis)
        return np.append(error, [(p[2] - 0.06) * 0.4, (p[3] - 0.45) * 0.12])

    for _ in range(8):
        error = residual(params)
        jacobian = np.stack(
            [(residual(params + delta) - error) / 1e-5 for delta in np.eye(4)[active] * 1e-5],
            axis=1,
        )
        step = np.linalg.lstsq(jacobian, error, rcond=None)[0]
        params[active] -= step
        params = np.clip(params, [0.05, -0.08, 0.045, 0.38], [0.40, 0.08, 0.09, 0.55])
        if np.linalg.norm(step) < 1e-6:
            break
    return params[:2]


class BalancePolicy:
    """One instance per episode. No access to the seed, simulator or case layout."""

    def __init__(self):
        self.measurements = []
        self.cube = -1

    def act(self, obs):
        trace = obs["needle_deg"]
        level = obs["level"]
        if level == 1:
            # At the innermost mark only the heaviest cube cancels the reference.
            if trace and abs(trace[-1]) < 1:
                return f"place {self.cube} 80"
            self.cube += 1
            return f"probe {self.cube} 80" if self.cube < 2 else "place 2 80"

        if trace:
            self.measurements.append((self.distance, trace))
        if len(self.measurements) < 3:
            self.distance = 90
            return f"probe {len(self.measurements)} {self.distance}"

        # Rank at 200 ms, before the lightest reaches the stop. A second
        # lever arm separates the heaviest cube's moment from a constant bias.
        cube = max(range(3), key=lambda i: self.measurements[i][1][4])
        first = self.measurements[cube]
        if level >= 3 and len(self.measurements) == 3:
            self.distance = 55 if first[1][4] > 0 else 125
            return f"probe {cube} {self.distance}"
        mass, trim_x = _identify(level, [first, *self.measurements[3:]])
        moment = 0.1 * obs["final_reference_mm"] - 40 * trim_x
        mm = min(250, max(50, round(moment / mass)))
        return f"place {cube} {mm}"
