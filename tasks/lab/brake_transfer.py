"""Private calibration for level-three Blind Brake transfer trials.

Each block of four shares a single target. Each wax is paired once with each
front payload. The other blue puck carries the remaining ballast. The final
column is a feasibility witness for the numerical Panda trajectory only.
"""

# Target x (mm), coefficient of sliding friction, front mass (g), launch (ms).
_CASES = (
    (47, 0.180, 50, 270),
    (47, 0.120, 50, 330),
    (47, 0.120, 75, 300),
    (47, 0.180, 75, 250),
    (70, 0.135, 75, 240),
    (70, 0.135, 50, 270),
    (70, 0.180, 50, 230),
    (70, 0.180, 75, 210),
)


def config(seed):
    """Cycle the eight transfer conditions after the original eight seeds."""
    if type(seed) is not int or seed < 8:
        raise ValueError("Blind Brake transfer seeds start at 8")
    return _CASES[(seed - 8) % len(_CASES)]


def reference_endpoint(seed):
    """Private launch and withdrawal x in mm. Never send these poses to the actor."""
    # Center the two most marginal landings and separate the 240 and 230 ms
    # strokes under cross-platform variation in the bumper contact solver.
    return {12: -80.75, 13: -79.35, 14: -80.84}.get(8 + (seed - 8) % len(_CASES), -80.15)
