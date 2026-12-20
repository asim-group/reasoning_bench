"""Transfer tests crossing two physical apertures with two unseen brake settings."""

from math import cos, exp, log, sin, sqrt
from random import Random

START = 160
STOP = 224
RESISTANCE_START = 240
RESISTANCE_SOURCES = (182, 183, 206, 207, 160, 161, 162, 163)
# Engineering perturbation in N for the slide joints, independent of viscous drag.
SLIDE_LOSS = (0.010, 0.002, 0.002)
# Each row is a real two-stage viscous damper, tuned for the public lift.
# The two rows on each line coincide in the later exposure. Rows separated
# by two have identical initial travel before the second shoe engages.
CROSSED = (
    (7.3576, 10.0, 84),
    (6.1347, 14.0, 84),
    (7.3576, 11.3122, 84),
    (6.1347, 15.7626, 84),
    (7.4467, 9.5390, 72),
    (5.9911, 14.2330, 72),
    (7.4467, 10.9124, 72),
    (5.9911, 16.1812, 72),
)


def crossed(seed):
    return STOP <= seed < STOP + len(CROSSED)


def resistance(seed):
    return RESISTANCE_START <= seed < RESISTANCE_START + len(RESISTANCE_SOURCES)


def variable(seed):
    return START <= seed < STOP or crossed(seed) or resistance(seed)


def settings(seed):
    """Before the crossed trials, XOR 1 changes drag and XOR 2 moves the port."""
    if crossed(seed):
        return CROSSED[seed - STOP]
    if resistance(seed):
        return settings(RESISTANCE_SOURCES[seed - RESISTANCE_START])
    if not variable(seed):
        raise ValueError("Expected a variable port seed")
    group, offset = divmod(seed - START, 4)
    rng = Random(f"moving-port-v1-{group}")
    first = round(rng.uniform(5, 7.5), 4)
    brakes = [round(rng.uniform(8, 11.4), 4), round(rng.uniform(13.6, 17), 4)]
    ports = [rng.randint(68, 74), rng.randint(82, 88)]
    rng.shuffle(brakes)
    rng.shuffle(ports)
    return first, brakes[offset % 2], ports[offset // 2]


def _free_travel(initial_distance):
    # First 6 mm of spring relaxation under the 400 g carriage's own drag.
    # With k=.85 and b=1, decay is 1.25/s and damped frequency is .75 rad/s.
    lo, hi = 0.0, 0.3
    for _ in range(40):
        t = (lo + hi) / 2
        scale = initial_distance * exp(-1.25 * t)
        s = sin(0.75 * t) / 0.75
        if scale * (cos(0.75 * t) + 1.25 * s) > initial_distance - 6:
            lo = t
        else:
            hi = t
    return t, scale * 0.85 / 0.4 * s


def _damped_travel(start, end, speed, mass, drag):
    # Project onto the slow mode of the damped spring. The other exponential
    # has decayed by the end of each leg at these travel distances.
    slow = 1.7 / (drag + sqrt(drag**2 - 3.4 * mass))
    fast = drag / mass - slow
    amplitude = (fast * start - speed) / (fast - slow)
    return log(amplitude / end) / slow, slow * end


def reference_ms(first, second, port, *, resistance=False):
    """Private open-loop feasibility estimate. The task grader never reads this."""
    # For motion in +X, sliding resistance F shifts the spring equilibrium
    # left by F/k. Each shoe adds its dry resistance only after engagement.
    loss = SLIDE_LOSS if resistance else (0, 0, 0)
    x0, x1, x2 = (366 - 1000 * sum(loss[:i]) / 0.85 for i in (1, 2, 3))
    free, speed = _free_travel(x0 + 84)
    # Each initially stationary 80 g shoe joins the carriage on contact.
    initial, speed = _damped_travel(x1 + 78, x1 + 10, 0.4 * speed / 0.48, 0.48, first)
    final, _ = _damped_travel(x2 + 10, x2 - port, 0.48 * speed / 0.56, 0.56, second)
    # The reference starts transfer at the second exposure, pauses for
    # 300 ms, then takes about 145 ms from opening to rim crossing.
    return 10 * round(100 * (free + initial + final - 2.140 - 0.300 - 0.145))
