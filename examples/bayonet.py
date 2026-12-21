"""Use the two opposing pocket faces to set a calibrated wrist rotation."""

from math import pi
from pathlib import Path
from runpy import run_path

import numpy as np

if __package__:
    from examples.pendulum_dock import stroke
else:
    stroke = run_path(str(Path(__file__).with_name("pendulum_dock.py")))["stroke"]


def bearing(rgb, *, outer=False, front=False):
    """Intersect camera rays with the pocket plane, 100 mm above the bench."""
    if np.shape(rgb) != (512, 512, 3):
        raise ValueError("Expected the 512 px oblique Bayonet camera")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    row, col = np.nonzero(np.minimum(g - r, b - r) > 36)
    scale = np.tan(np.deg2rad(12)) / 256
    u, v = (col + 0.5 - 256) * scale, (256 - row - 0.5) * scale
    distance = 420 / (0.80857 - 0.58840 * v)
    pos = distance * u + 1j * (distance * (0.58840 + 0.80857 * v) - 310)
    inner, edge = (37, 42) if outer else (29, 43)
    rim = pos[(abs(pos) > inner) & (abs(pos) < edge)]
    if front:
        rim = rim[rim.imag < 0]
    if len(rim) < 45 or (not front and min(np.sum(rim.real > 0), np.sum(rim.real < 0)) < 45):
        raise ValueError("Could not locate both teal pockets")
    # Squaring folds the opposing arcs onto the same direction.
    return float(np.angle(np.mean(rim**2), deg=True) / 2)


def move(depth, angle, gap, ms):
    low, high = stroke(0, 100), stroke(0, 100, 60, True)
    q = [a - depth * (b - a) / 60 for a, b in zip(low[:7], high[:7])]
    q[-1] -= angle * pi / 180
    return [*q, gap, ms]


def sequence(angle, depth=14):
    return [
        stroke(0, 560, 60, True),
        stroke(0, 430, 60),
        stroke(0, 260, 24),
        move(depth, 0, 24, 360),
        move(depth, angle, 24, 780),
        move(5, angle, 24, 380),
        move(5, angle, 56, 310),
        move(-50, angle, 56, 460),
    ]


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.commands = None

    def act(self, obs):
        if self.commands is None:
            self.commands = sequence(round(bearing(obs["rgb"])))
        return self.commands.pop(0) if self.commands else "stop"


def load_sequence(shallow, stiff):
    # Each silver recess lies 20 degrees beyond or before its teal neighbour.
    # The short turn is always below 40 degrees and the long one above it.
    if stiff:
        return sequence(shallow)
    deep = shallow + (1 if shallow > 0 else -1) * (20 if abs(shallow) < 40 else -20)
    commands = sequence(deep)
    commands[5] = move(9, deep, 24, 380)
    commands[6] = move(9, deep, 56, 310)
    return commands


class Load(Policy):
    """Locate the shallow seat, probe vertically and decide after compression."""

    def reset(self):
        self.commands = None
        self.probed = False

    def angle(self, rgb):
        return round(bearing(rgb))

    def finish(self, stiff):
        return load_sequence(self.shallow, stiff)[4:]

    def act(self, obs):
        if self.commands is None:
            self.shallow = self.angle(obs["rgb"])
            self.commands = sequence(0)[:4]
        if not self.commands and not self.probed:
            reaction = -sum(obs["pad_history"][-1]["downward_n"])
            self.commands = self.finish(reaction > 3.0)
            self.probed = True
        return self.commands.pop(0) if self.commands else "stop"


class RimLoad(Load):
    """Read the outer 5 mm of the shelf, away from occlusion by the tab."""

    def angle(self, rgb):
        return round(bearing(rgb, outer=True))


class Gentle(RimLoad):
    """Release slightly below the shelf to avoid sustained upward traction."""

    def finish(self, stiff):
        moves = super().finish(stiff)
        depth = 5.1 if stiff else 9.6
        # Displace the arm to the new depth without changing the wrist turn.
        angle = (move(14, 0, 24, 780)[6] - moves[0][6]) * 180 / pi
        moves[1:3] = [move(depth, angle, 24, 380), move(depth, angle, 56, 310)]
        return moves


class Interlock(Policy):
    """Measure spring reaction and probe the two covered gates separately."""

    ledge = False
    crossing_depth = 6
    release_depths = (9.6, 5.1)
    turn_correction = 0.0

    def reset(self):
        self.commands = None
        self.gate = -1

    def blocked(self, pads):
        return sum(pads["normal_n"]) > 16.5

    def act(self, obs):
        if self.commands is None:
            self.shallow = round(bearing(obs["rgb"], front=True))
            self.sign = 1 if self.shallow > 0 else -1
            if self.ledge:
                self.shallow = self.sign * (68 if abs(self.shallow) < 78 else 88)
            self.commands = sequence(0)[:4]
        if self.commands:
            return self.commands.pop(0)
        if self.gate == 2:
            return "stop"
        pads = obs["pad_history"][-1]
        if self.gate == -1:
            self.stiff = -sum(pads["downward_n"]) > 3
        else:
            start = (27 if self.ledge else 20) * self.gate
            end = self.sign * (start + (27 if self.ledge else 21))
            if self.blocked(pads):
                if self.ledge:
                    self.commands.append(move(14, self.sign * (start + 1.1), 24, 400))
                depth = self.crossing_depth
                self.commands.extend(
                    [
                        move(
                            depth,
                            self.sign * (start + (1.1 if self.ledge else 1)),
                            24,
                            400 if self.ledge else 320,
                        ),
                        move(depth, end, 24, 410),
                        move(14, end, 24, 320),
                    ]
                )
            else:
                self.commands.append(move(14, end, 24, 410))
        self.gate += 1
        if self.gate < 2:
            probe = 27 * self.gate + 9.5 if self.ledge else 20 * self.gate + 3.5
            self.commands.append(move(14, self.sign * probe, 24, 240))
        else:
            self.commands.extend(self.release())
        return self.commands.pop(0)

    def release(self):
        angle = self.shallow
        if not self.stiff:
            angle += self.sign * (20 if abs(angle) < (78 if self.ledge else 65) else -20)
        angle -= self.sign * self.turn_correction
        depth = self.release_depths[int(self.stiff)]
        return [
            move(14, angle, 24, 520),
            move(depth, angle, 24, 380),
            move(depth, angle, 56, 310),
            move(-50, angle, 56, 460),
        ]


class Ledge(Interlock):
    """Back out of a blocked slot before lifting across the ledge."""

    ledge = True
    crossing_depth = 4.8


class Clearance(Ledge):
    """Increase pin clearance and reduce upward traction before release."""

    crossing_depth = 4.3
    release_depths = (10.0, 5.5)
    turn_correction = 0.2


class Cartridge(Clearance):
    """Infer the hidden 4 mm extension from the second obstruction."""

    def act(self, obs):
        if self.commands == [] and self.gate == 1 and self.blocked(obs["pad_history"][-1]):
            # Both pins must pass high at the second gate. Teal is deep.
            self.shallow = self.sign * (156 - abs(self.shallow))
        return super().act(obs)


class TwoPads(Cartridge):
    """Distinguish a loaded guide from a one-sided pull on the tab."""

    def blocked(self, pads):
        if min(pads["normal_n"]) == 0 and sum(pads["downward_n"]) > 0:
            return False
        return super().blocked(pads)


class Sweep(Ledge):
    """Choose the seat from the initial press, then ignore both gate reactions."""

    def path(self, pads, start):
        # Relative turn, depth, opening, duration. Repeat at each gate.
        return [
            (14, 14, 24, 300),
            (6, 14, 24, 140),
            (6, 4.8, 24, 180),
            (27, 4.8, 24, 370),
            (27, 14, 24, 320),
        ]

    def act(self, obs):
        if self.commands is None or self.commands:
            return super().act(obs)
        if self.gate == 2:
            return "stop"
        pads = obs["pad_history"][-1]
        self.stiff = -sum(pads["downward_n"]) > 3
        for start in (0, 27):
            path = self.path(pads, start)
            self.commands.extend(
                move(depth, self.sign * (start + angle), gap, ms) for angle, depth, gap, ms in path
            )
        self.gate = 2
        self.commands.extend(self.release())
        return self.commands.pop(0)


class PressSweep(Sweep):
    """Choose one of two fixed traversals once, before contacting a gate."""

    def path(self, pads, start):
        if pads["normal_n"][0] <= 9.5:
            return super().path(pads, start)
        return [
            (14, 14, 20, 300),
            (5, 14, 20, 270),
            (5, 1 if start or self.stiff else 0, 20, 300),
            (27, 4.8, 24, 370),
            (27, 14, 24, 320),
        ]
