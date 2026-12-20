"""Visual feedback baseline for the 6 × 6 SO-101 precision Marble Maze.

Only current RGB, measured tray pose and grasp status enter this controller.
It is calibrated to the benchmark camera, colors, 36 mm cells and 20 Hz actions.
It can attempt isolated covered cells, but stops on long blind stretches.
"""

from heapq import heappop, heappush
from itertools import product

import numpy as np

CELL = 0.036
DT = 0.05


def screws(rgb):
    """Find the center and projected half-axes from the four brass corner caps."""
    h, w = rgb.shape[:2]
    points = []
    for top, left in product((0.16, 0.84), repeat=2):
        x = round(w * left)
        y = round(h * top)
        v = round(h * 0.03)
        r, g, b = np.moveaxis(rgb[y - v : y + v, x - v : x + v, :3].astype(np.int16), -1, 0)
        yy, xx = np.nonzero((r > 145) & (g > 88) & (r - b > 68) & (g - b > 35))
        if len(xx) < 4:
            raise ValueError("Missing tray corner")
        points.append([x - v + xx.mean() + 0.5, y - v + yy.mean() + 0.5])
    tl, tr, bl, br = np.array(points)
    return np.mean(points, axis=0), np.column_stack(
        ((tr + br - tl - bl) / 4, (tl + tr - bl - br) / 4)
    )


def red(rgb):
    r, g, b = np.moveaxis(rgb[:, :, :3].astype(np.int16), -1, 0)
    return (r - g > 70) & (r - b > 110)


def floorplan(rgb):
    """Use the initial, level view to infer traversable edges, pits and occluders."""
    center, frame = screws(rgb)
    r, g, b = np.moveaxis(rgb[:, :, :3].astype(np.int16), -1, 0)
    target = (g > r + 85) & (g > b + 55) & (b > 45)
    yy, xx = np.nonzero(target)
    if not len(xx):
        raise ValueError("Missing green goal in reset RGB")
    goal = np.array([xx.mean() + 0.5, yy.mean() + 0.5])
    # Top-right green disc and bottom-left ball mark opposite corners.
    scale = (goal - center) / np.array([2.5, -2.5])
    transform = np.diag([scale[0], -scale[1]])
    warn = red(rgb)
    wall = (r < 115) & (b > r + 12)

    def sample(mask, cell, fraction):
        x, y = np.rint(center + transform @ (np.array(cell) - 2.5)).astype(int)
        radius = round(scale.mean() * fraction)
        return mask[y - radius : y + radius, x - radius : x + radius].mean()

    nodes = set(product(range(6), repeat=2))
    pits = {p for p in nodes if p != (0, 0) and sample(warn, p, 0.46) > 0.025}
    covers = {p for p in nodes if p != (5, 5) and sample(wall, p, 0.28) > 0.75}
    graph = {node: [] for node in nodes - pits}
    for (x, y), edges in graph.items():
        for a, b in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]:
            if (a, b) not in graph:
                continue
            unknown = int((x, y) in covers) + int((a, b) in covers)
            if unknown == 2:
                continue
            if not unknown and sample(wall, ((x + a) / 2, (y + b) / 2), 0.08) > 0.16:
                continue
            edges.append((a, b))
    return graph, pits, covers, np.abs(frame.diagonal()) / scale * CELL


def search(graph, covers, start):
    """Prefer fully observed paths, allowing an occasional covered waypoint."""
    queue = [(0, [start])]
    seen = set()
    while queue:
        cost, path = heappop(queue)
        cell = path[-1]
        if cell in seen:
            continue
        if cell == (5, 5):
            return path
        seen.add(cell)
        for nxt in graph[cell]:
            if nxt not in seen:
                heappush(queue, (cost + 1 + 40 * (nxt in covers), path + [nxt]))
    return []


def location(cell):
    return (np.array(cell) - 2.5) * CELL


class Policy:
    drag_gain = 0.006
    max_hidden_steps = 28

    def __init__(self):
        self.reset()

    def reset(self):
        self.path = None
        self.position = None
        self.velocity = np.zeros(2)
        self.index = 0
        self.missing = 0
        self.predicted_frames = 0
        self.accel = np.zeros(2)
        self.stuck = 0
        self.replans = 0

    def observe(self, rgb, tilt):
        """Remove red pit rims, then map the orange centroid to tray coordinates."""
        center, frame = screws(rgb)
        h, w = rgb.shape[:2]
        x0, y0 = np.rint(center).astype(int)
        r = round(h * 0.33)
        mask = red(rgb[y0 - r : y0 + r, x0 - r : x0 + r])
        for pit in self.pits:
            px, py = np.rint(center + frame @ ((np.array(pit) - 2.5) * CELL / self.span)).astype(
                int
            )
            px += r - x0
            py += r - y0
            rr = round(h * 0.05)
            mask[py - rr : py + rr, px - rr : px + rr] = False
        ys, xs = np.nonzero(mask)
        self.fraction = len(xs) / (h * w)
        if self.fraction < 0.00043:
            return None
        z = np.array([xs.mean() + 0.5 + x0 - r, ys.mean() + 0.5 + y0 - r])
        # Compensate for height difference between the marble and corner caps.
        return np.linalg.solve(frame, z - center) * self.span + 0.006 * tilt

    def route(self, start):
        return search(self.graph, self.covers, start)

    def replan(self, start, retreat=False):
        """Brake before turns and partially observed passages."""
        self.path = self.route(start)
        if not self.path:
            return False
        self.index = 0
        self.stuck = 0
        self.points = [start] if retreat else []
        for a, b, c in zip(self.path, self.path[1:], self.path[2:]):
            if (a[0] != c[0] and a[1] != c[1]) or b in self.covers or c in self.covers:
                self.points.append(b)
        self.points.append(self.path[-1])
        return True

    def act(self, obs):
        if obs.get("rgb") is None:
            raise ValueError("This policy requires --camera-only with RGB")
        rgb = obs["rgb"]
        if self.path is None:
            self.graph, self.pits, self.covers, self.span = floorplan(rgb)
            if not self.replan((0, 0)):
                return "stop"
        if not obs["grasped"]:
            return [1, 1, -1, -1, 0]
        if obs["proprio"][2] < 0.060:
            return [1, 1, 0.42, 0.42, 0]
        roll, pitch = obs["proprio"][3:5]
        tilt = np.array([pitch, -roll])
        reading = self.observe(rgb, tilt)
        # A rolling solid sphere accelerates at roughly 5g/7 times the slope.
        accel = 7 * tilt
        if self.position is None:
            if reading is None:
                return "stop"
            self.position = reading
        else:
            drag = self.drag_gain * self.velocity / max(0.01, np.linalg.norm(self.velocity))
            predicted_v = self.velocity + DT * ((accel + self.accel) / 2 - drag)
            predicted = self.position + (0.5 * DT) * (self.velocity + predicted_v)
            # Ignore partial silhouettes near the prediction and limit blind travel.
            if (
                reading is None
                or self.fraction < 0.00082
                and np.linalg.norm(reading - predicted) < 0.004
            ):
                self.missing += 1
                self.predicted_frames += 1
                if self.missing > self.max_hidden_steps:
                    return "stop"
                self.velocity = predicted_v
                self.position = predicted
            else:
                if self.missing:
                    self.velocity = predicted_v
                else:
                    self.velocity = (reading - self.position) / DT + (0.5 * DT) * accel
                self.position = reading
                self.missing = 0
        self.accel = accel
        goal = self.points[self.index]
        error = location(goal) - self.position
        # A stationary visible ball at a covered entrance suggests a hidden wall.
        if (
            goal in self.covers
            and not self.missing
            and np.linalg.norm(self.velocity) < 0.012
            and np.linalg.norm(error) > 0.016
        ):
            self.stuck += 1
            if self.stuck >= 6:
                current = tuple(np.rint(self.position / CELL + 2.5).astype(int))
                if goal not in self.graph.get(current, []):
                    return "stop"
                self.graph[current].remove(goal)
                self.graph[goal].remove(current)
                self.replans += 1
                if not self.replan(current, True):
                    return "stop"
                error = location(current) - self.position
        else:
            self.stuck = 0
        if (
            self.index < len(self.points) - 1
            and np.linalg.norm(error) < 0.003
            and np.linalg.norm(self.velocity) < 0.027
        ):
            self.index += 1
            error = location(self.points[self.index]) - self.position
        # Differential wrist heights control lateral acceleration.
        kp, kd = (14, 5.5) if self.index == len(self.points) - 1 else (25, 7)
        x, y = np.clip(kp * error - kd * self.velocity, -0.46, 0.46)
        return [1.0, 1.0, 0.42 - 0.445 * x, 0.42 + 0.445 * x, -y]
