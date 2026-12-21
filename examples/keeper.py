"""Direct Panda control for covered Spring Latch on the standard Lab bench.

The only live inputs to the decision are the two measured fingertip normal
loads after the press and after a short forward stroke. The following motor
targets were calibrated offline. Every row specifies seven joint angles in
radians, jaw aperture in mm and duration in ms. The actor never runs IK.
"""

# Start at the center, press by 12 mm and shear gently. Subsequent attempts
# back away before pressing by 18 mm and 24 mm. Extra travel compensates for
# fingertip slip when an ear meets the edge of the housing.
_PROBES = (
    (-0.198156, 0.179239, 0.019636, -2.371156, -0.00628, 2.550353, 0.611777, 0, 1250),
    (-0.197089, 0.293558, 0.017784, -2.37091, -0.011204, 2.664398, 0.615284, 0, 740),
    (-0.195979, 0.358748, 0.016154, -2.363059, -0.013914, 2.721728, 0.617251, 0, 660),
    (-0.199535, 0.338202, 0.015723, -2.400218, -0.013294, 2.738349, 0.612924, 0, 510),
    (-0.197596, 0.349382, 0.015976, -2.380011, -0.013648, 2.729318, 0.615318, 0, 500),
    (-0.197257, 0.365279, 0.01551, -2.377374, -0.014261, 2.742576, 0.615769, 0, 480),
    (-0.200175, 0.34923, 0.015186, -2.406931, -0.013819, 2.756091, 0.612298, 0, 490),
    (-0.197274, 0.365279, 0.015525, -2.377374, -0.014274, 2.742576, 0.615779, 0, 500),
    (-0.196916, 0.381307, 0.015042, -2.374442, -0.014871, 2.755671, 0.616222, 0, 480),
    (-0.200702, 0.361325, 0.014668, -2.411965, -0.014399, 2.773219, 0.61185, 0, 490),
)

# Finish each attempt at Y = 42.5 mm and then withdraw vertically.
_FINISH = (
    (
        (-0.210403, 0.280435, 0.014293, -2.504037, -0.011315, 2.784424, 0.599331, 0, 750),
        (-0.214905, 0.081253, 0.020304, -2.51263, -0.003164, 2.593864, 0.593431, 0, 780),
    ),
    (
        (-0.210295, 0.297834, 0.014001, -2.501256, -0.012232, 2.799039, 0.600009, 0, 750),
        (-0.21572, 0.081255, 0.021104, -2.512629, -0.003289, 2.593864, 0.593521, 0, 780),
    ),
    (
        (-0.210167, 0.315365, 0.013682, -2.498166, -0.013168, 2.813476, 0.600705, 0, 750),
        (-0.216633, 0.081256, 0.022001, -2.512629, -0.003429, 2.593863, 0.593622, 0, 780),
    ),
)
# Keep pushing down while still at the first contact, without retreating.
_PRESS_THROUGH = (
    (-0.198846, 0.370569, 0.014773, -2.394607, -0.014552, 2.765104, 0.613856, 0, 490),
    (-0.210101, 0.315364, 0.013625, -2.498166, -0.013113, 2.813477, 0.600665, 0, 750),
    (-0.216539, 0.081256, 0.02191, -2.512629, -0.003415, 2.593863, 0.593611, 0, 780),
)


class Policy:
    """Compare load changes across each push, then choose the seating height."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.choice = None

    def blocked(self, obs):
        history = obs.get("pad_history", [])
        if len(history) < 2:
            raise ValueError("Covered Spring Latch needs servo fingertip readings")
        before, after = history[-2:]

        def load(sample):
            return sum(round(value, 1) for value in sample["normal_n"])

        return load(after) - load(before) > 0.9

    def act(self, obs):
        k = self.step
        if self.choice is None:
            if k in (4, 7) and not self.blocked(obs):
                self.choice = 0 if k == 4 else 1
            elif k == len(_PROBES):
                self.choice = 2
        path = _PROBES
        if self.choice is not None:
            path = _PROBES[: 4 + 3 * self.choice] + _FINISH[self.choice]
        if k >= len(path):
            return "stop"
        self.step += 1
        return list(path[k])


class Reversed(Policy):
    """Treat increased load as clearance, reversing the contact interpretation."""

    def blocked(self, obs):
        return not super().blocked(obs)


class _Fixed(Policy):
    def act(self, obs):
        if self.step >= len(self.path):
            return "stop"
        self.step += 1
        return list(self.path[self.step - 1])


class FixedShallow(_Fixed):
    path = _PROBES[:4] + _FINISH[0]


class FixedMiddle(_Fixed):
    path = _PROBES[:7] + _FINISH[1]


class FixedDeep(_Fixed):
    path = _PROBES + _FINISH[2]


class Overpress(_Fixed):
    """Test a fixed compression sweep that skips the retreat between probes."""

    path = _PROBES[:4] + _PRESS_THROUGH
