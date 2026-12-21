"""Scale Transfer via visual localization, a test lift and direct Panda joint feedback.

No joint vectors are stored. Each action uses the current reported Jacobian
once. The end-effector setpoints are in the public workbench coordinates.
"""

import re

import numpy as np

SLOPE = -np.pi / 10
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def pitch(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def plug_score(rgb, mark, eye=(0, -660, 850)):
    """Project the top of a 50 mm reference cube and measure its brass fill plug."""
    # The beam starts on the left stop. The plug lies 58.5 mm above its center plane.
    point = np.array([0, 100, 180]) + pitch(SLOPE) @ [-mark, 0, 58.5]
    return brass_score(rgb, point - eye)


def brass_score(rgb, relative):
    """Score a circular region around the expected plug position in a wide view."""
    up = np.array([0, 0.69441489, 0.71957485])
    depth = relative @ [0, up[2], -up[1]]
    focal = rgb.shape[0] / (2 * np.tan(np.deg2rad(19)))
    u, v = (np.array(rgb.shape[1::-1]) - 1) / 2 + focal * np.array(
        [relative[0], -up @ relative]
    ) / depth
    radius = rgb.shape[0] * 5 / 512
    row, col = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    patch = (col - u) ** 2 + (row - v) ** 2 <= radius**2
    red, green, blue = rgb[patch, :3].astype(float).T
    return float(np.mean(np.clip(np.minimum(red - blue, green - blue) - 15, 0, 110)))


def reference_mm(obs, mounts=((0, -660, 850),)):
    prompt = obs["prompt"]
    explicit = re.search(r"reference is (\d+) mm left", prompt, re.IGNORECASE)
    if explicit:
        return int(explicit[1])
    listed = re.search(r"marks in mm are ([0-9, ]+)", prompt)
    if "rgb" not in obs or not listed:
        raise ValueError("Scale Transfer level 3 requires the top RGB view and candidate marks")
    marks = [int(n) for n in listed[1].split(",")]
    rgb = obs["rgb"]
    plug = np.array([120, -115, 50])
    eye = max(mounts, key=lambda pose: brass_score(rgb, plug - pose))
    return max(marks, key=lambda mark: plug_score(rgb, mark, eye))


def joint_step(obs, xyz, angle, gap, ms):
    """Apply one damped least-squares servo correction in the world frame."""
    q = np.asarray(obs["joints"]["qpos"])
    x = np.asarray(obs["tip_mm"])
    rotation = np.asarray(obs["tool_rotation_world"])
    residual = pitch(angle) @ DOWN @ rotation.T
    turn = (residual - residual.T)[[2, 0, 1], [1, 2, 0]] / 2
    # Match the units of angular and Cartesian errors at a 160 mm lever.
    delta = np.r_[np.asarray(xyz) - x, turn * 160]
    jac = np.array(obs["jacobian_mm_rad_per_rad"], dtype=float)
    jac[3:] *= 160
    dq = jac.T @ np.linalg.solve(jac @ jac.T + 2 * np.eye(6), delta)
    low, high = np.asarray(obs["joint_limits_rad"]).T
    target = np.clip(q + dq, low + 0.0001, high - 0.0001)
    return [*np.round(target, 7).tolist(), gap, ms]


class Policy:
    """Read the fixed reference and infer the moving load from the lifted cube."""

    lateral = 0
    normal_gap = 1.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.mark = self.load = self.target = None
        self.plan = [
            ([120, -115, 151], 0, 70, 760),
            ([120, -115, 92], 0, 70, 1000),
            ([120, -115, 40], 0, 70, 800),
            ([120, -115, 25], 0, 70, 550),
            ([120, -115, 25], 0, 44, 400),
            ([120, -115, 74], 0, 44, 790),
            ([120, -115, 137], 0, 44, 1000),
        ]

    def reference(self, obs):
        return reference_mm(obs)

    def estimate_mass(self, reading):
        self.load = sum(round(v, 1) for v in reading["downward_n"])
        if self.load < 0.5:
            return None
        # The public possibilities are 120 and 200 g. Compare with their midpoint.
        return 120 if self.load < 0.160 * 9.81 else 200

    def offset_mm(self, obs):
        return 0

    def carry(self, obs):
        mass = self.estimate_mass(obs["pad_history"][-1])
        if mass is None:
            return
        self.target = 100 * self.mark / mass - self.offset_mm(obs)
        rot = pitch(SLOPE)
        normal = rot[:, 2]
        dock = np.array([0, 100, 180]) + rot @ [self.target, -self.lateral, 33.5]
        self.plan += [
            ([120, -115, 170], 0, 44, 1080),
            ([120, -105, 257], 0, 44, 1080),
            ([120, -65, 326], 0, 44, 1000),
            ([dock[0], 14, 333], SLOPE * 0.57, 44, 1150),
            ([dock[0] - 20, 93 - self.lateral, 328], SLOPE, 44, 1220),
            (dock + 42 * normal, SLOPE, 44, 1050),
            (dock + 14 * normal, SLOPE, 44, 760),
            (dock + (1 + self.normal_gap) * normal, SLOPE, 44, 580),
            (dock + self.normal_gap * normal, SLOPE, 44, 320),
            (dock + self.normal_gap * normal, SLOPE, 79, 240),
            (dock + 42 * normal, SLOPE, 79, 650),
            (dock + 120 * normal, SLOPE, 79, 750),
        ]

    def act(self, obs):
        if self.step == 0:
            self.mark = self.reference(obs)
        if self.step == 7:
            self.carry(obs)
        if self.step >= len(self.plan):
            return "stop"
        waypoint = self.plan[self.step]
        self.step += 1
        return joint_step(obs, *waypoint)


class AlwaysLight(Policy):
    """Ablation that ignores the lifted load."""

    def estimate_mass(self, reading):
        return 120


class FixedReference(Policy):
    """Ablation that ignores the reference image."""

    def reference(self, obs):
        return 240


class Moment(Policy):
    """A positive world Y moment means the center of mass sits to the right."""

    def offset_mm(self, obs):
        moment = obs["pad_history"][-1]["moment_y_nm"]
        return 7 if moment > 0 else -7


class ReversedMoment(Moment):
    """Control that preserves the measured weight but reverses the inferred eccentricity."""

    def offset_mm(self, obs):
        return -super().offset_mm(obs)


class EarlyTraction(Policy):
    """Use only the differential vertical pull at the preceding low lift."""

    def offset_mm(self, obs):
        left, right = obs["pad_history"][-2]["downward_n"]
        return 7 if right > left else -7


class Gimbal(Policy):
    """Turn joint 7 while airborne, then restore the original grasp attitude."""

    yaw = np.pi / 6
    probe_ms = 900
    # Extra margin for the low corner as the gripped cube rolls between the pads.
    normal_gap = 1.65

    def reset(self):
        super().reset()
        self.probe = 0
        self.horizontal = 0
        self.lateral = 0
        self.torque = []

    def offset_mm(self, obs):
        return self.horizontal

    def project(self, first, turned, weight):
        # The world-Y torque senses x = x0 cos(yaw) - y0 sin(yaw).
        # The known offset is 7 mm along one of the two axes. Compare the
        # initial X projection to the midpoint between zero and 7 mm.
        if abs(first) > 0.0035 * weight:
            return (7 if first > 0 else -7), 0
        return 0, (-7 if turned > 0 else 7)

    def act(self, obs):
        if self.step == 7 and self.probe < 2:
            q = obs["joints"]["qpos"].copy()
            reading = obs["pad_history"][-1]
            self.torque.append(reading["moment_y_nm"])
            if self.probe == 0:
                if self.estimate_mass(reading) is None:
                    return "stop"
                # The last joint points down, so subtract to produce a positive world yaw.
                self.zero = q[6]
                q[6] -= self.yaw
            else:
                self.horizontal, self.lateral = self.project(*self.torque, self.load)
                q[6] = self.zero
            self.probe += 1
            return [*q, 44, self.probe_ms]
        return super().act(obs)


class NoProbe(Gimbal):
    """Same duration and grip as the yaw probe, positive Y guess at zero moment."""

    yaw = 0


class ReverseY(Gimbal):
    """Keep the active probe but invert the inferred transverse sign."""

    def project(self, first, turned, weight):
        x, y = super().project(first, turned, weight)
        return x, -y


class Planar(Gimbal):
    """Calibrate the camera from the loose weight and measure both lever arms."""

    yaw = np.pi / 2
    probe_ms = 1480
    normal_gap = 1.95
    mounts = ((-12, -660, 838), (12, -660, 862))

    def reference(self, obs):
        return reference_mm(obs, self.mounts)

    def project(self, first, turned, weight):
        # A quarter turn maps initial +Y to world -X. Use the nearest nominal
        # mass to reduce quantization error in the measured downward forces.
        force = (0.120 if weight < 0.160 * 9.81 else 0.200) * 9.81
        # In this grip the cube rolls slightly before the jaws clear it.
        # The 0.92 factor was calibrated on simulated transverse placements.
        return 1000 * first / force, -0.92 * 1000 * turned / force


class PlanarFixedCamera(Planar):
    """Assume the first mount without using the loose plug to calibrate."""

    mounts = Planar.mounts[:1]


class PlanarSigns(Planar):
    """Use the same measurements, but only keep the signs of the offsets."""

    def project(self, first, turned, weight):
        x, y = super().project(first, turned, weight)
        return np.copysign(3.75, x), np.copysign(3.75, y)
