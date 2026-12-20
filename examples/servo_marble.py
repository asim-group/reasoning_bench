"""Camera-guided joint commands for the two SO-101 arms on Runoff.

From the repository root with the simulation environment active, run

    reasoning-bench run --task marble-maze --maze runoff --robot so101 --track servo \
        --camera-only --seeds 0 --policy examples/servo_marble.py:Policy

The controller is calibrated for the standard home pose, camera and 20 Hz
command rate. Each output closes both grips and gives ten joint increments in
radians. It reads the reset map, recent marble positions from RGB, measured
tilt and the previous motor targets. Losing sight of the marble stops the run.
"""

from collections import deque
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

if __package__:
    from examples import runoff_marble as runoff
else:
    # The CLI loads path.py:Policy outside the examples package.
    runoff = SimpleNamespace(**run_path(str(Path(__file__).with_name("runoff_marble.py"))))


# Both grippers start aligned with the handles. The second pose raises the tray
# to about 64 mm. Each block of five follows one SO-101 arm's actuator order.
HOME = np.tile([0.0, 0.65, 0.15, 0.77080284, 1.61946949], 2)
CARRY = np.tile([0.0, 0.3395, 0.102, 1.1268, 1.61946949], 2)

# Fixed corrections calibrated from small joint perturbations near CARRY.
# Coordinating shoulder, elbow and wrist reduces lateral tray travel. The
# arms move together for roll and oppositely for pitch. No online IK is used.
ROLL = np.tile([0.0, 1.68, -2.53, 1.85, 0.0], 2)
PITCH = np.array([0.0, 0.44, 0.50, -0.94, 0.0, 0.0, -0.44, -0.50, 0.94, 0.0])


def pickup(step):
    """Latch, compensate for wrist sag, lift smoothly over 0.9 s, then settle."""
    if step < 5:
        q = HOME.copy()
        q[[3, 8]] -= 0.0026 * min(1, step / 2)
        return q
    if step < 23:
        phase = np.pi * (step - 4) / 18
        blend = 0.5 - 0.5 * np.cos(phase)
        q = HOME + blend * (CARRY - HOME)
        q[[3, 8]] -= 0.004 * np.sin(phase) + 0.0026 * (1 - blend)
        return q
    return CARRY


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.tilt = np.zeros(2)
        self.index = 1
        self.positions = deque(maxlen=3)
        self.tracker = runoff.visual.Policy()

    def plan(self, image):
        """Infer free cells from the level tray and keep every cell as a brake point."""
        clean, rims = runoff.separate(image)
        graph, self.tracker.pits, covers, self.tracker.span = runoff.visual.floorplan(clean)
        drops = runoff.apertures(clean, rims, self.tracker.span, graph)
        free = {
            cell: [n for n in edges if n not in drops]
            for cell, edges in graph.items()
            if cell not in drops
        }
        return runoff.visual.search(free, covers, (0, 0))

    def steer(self, image, proprio):
        roll, pitch = proprio[3:5]
        slope = np.array([pitch, -roll])
        clean, _ = runoff.separate(image)
        position = self.tracker.observe(clean, slope)
        if position is None:
            return None
        self.positions.append(position)
        elapsed = runoff.visual.DT * (len(self.positions) - 1)
        velocity = np.zeros(2)
        if elapsed:
            # Shift the average velocity to the current frame with a rolling
            # acceleration estimate of about 5g/7 times the measured slope.
            velocity = (position - self.positions[0]) / elapsed + 0.5 * elapsed * 7 * slope
        error = runoff.visual.location(self.path[self.index]) - position
        if (
            self.index + 1 < len(self.path)
            and np.linalg.norm(error) < 0.003
            and np.linalg.norm(velocity) < 0.021
        ):
            self.index += 1
            error = runoff.visual.location(self.path[self.index]) - position
        requested = np.clip((10 * error - 5 * velocity) / 7, -0.025, 0.025)
        self.tilt += np.clip(requested - self.tilt, -0.010, 0.010)
        return CARRY + PITCH * self.tilt[0] - ROLL * self.tilt[1]

    def act(self, obs):
        image = obs.get("rgb")
        previous = obs.get("robot", {}).get("target_rad")
        if image is None or np.shape(previous) != (10,):
            raise ValueError("Use Runoff with --robot so101 --track servo --camera-only")
        if self.step == 0:
            self.path = self.plan(image)
        if not self.path:
            return "stop"
        target = pickup(self.step) if self.step < 29 else self.steer(image, obs["proprio"])
        if target is None:
            return "stop"
        self.step += 1
        delta = np.clip(target - np.asarray(previous), -0.05, 0.05)
        return [1.0, 1.0, *delta.tolist()]
