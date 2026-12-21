r"""Direct, tactile Panda control of two covered three-depth Spring Latch channels.

    reasoning-bench run --task spring-latch --level 1 --seeds 192 193 194 \
        --interface servo --camera-only --pad-monitor report --max-calls 20 \
        --policy examples/precision_keeper.py:Policy --out runs/precision-latch

The motor table was calibrated offline on the standard fixture. Each row gives
seven absolute joint targets in radians, jaw opening in mm and duration in ms.
The controller reads only measured fingertip forces after each short push.
"""

# Close, compress by 12.5 mm, then push toward Y = 10.5 mm.
_START = (
    (-0.198156, 0.179239, 0.019636, -2.371156, -0.00628, 2.550353, 0.611777, 0, 1250),
    (-0.197089, 0.293558, 0.017784, -2.37091, -0.011204, 2.664398, 0.615284, 0, 740),
    (-0.195956, 0.360052, 0.016121, -2.362852, -0.013968, 2.722825, 0.61729, 0, 660),
    (-0.199352, 0.340468, 0.015713, -2.398329, -0.013383, 2.738726, 0.61317, 0, 510),
)

# Unload the first lip before compressing by 18.5 mm and trying again.
_FIRST_RETRY = (
    (-0.197253, 0.352568, 0.015983, -2.37642, -0.013761, 2.728913, 0.615751, 0, 500),
    (-0.196913, 0.36844, 0.015517, -2.373762, -0.014369, 2.742125, 0.616199, 0, 500),
    (-0.199391, 0.354761, 0.015246, -2.399001, -0.014001, 2.75369, 0.613266, 0, 510),
)

# Cross the first lip and reach the gap at nominal Y = 34.5 mm.
# Return to the shallow depth and probe the second lip at Y = 38.9 mm.
_FIRST_SHALLOW = (
    (-0.207525, 0.296388, 0.014659, -2.477795, -0.011917, 2.774129, 0.603014, 0, 850),
    (-0.209069, 0.288398, 0.014426, -2.492134, -0.011613, 2.780482, 0.601023, 0, 420),
)

_FIRST_MIDDLE = (
    (-0.207375, 0.313453, 0.014336, -2.475023, -0.01278, 2.788419, 0.603652, 0, 850),
    (-0.207765, 0.296389, 0.014872, -2.477794, -0.01209, 2.774128, 0.60314, 0, 560),
    (-0.20931, 0.288399, 0.014639, -2.492133, -0.011785, 2.780481, 0.601147, 0, 420),
)

# After two blocked probes, unload the lip and use 24 mm of compression.
_FIRST_DEEP = (
    (-0.19725, 0.36661, 0.015491, -2.377141, -0.014329, 2.743674, 0.615819, 0, 500),
    (-0.196921, 0.381307, 0.015047, -2.374442, -0.014876, 2.755671, 0.616225, 0, 480),
    (-0.207228, 0.32921, 0.014025, -2.472214, -0.013587, 2.801365, 0.604251, 0, 850),
    (-0.208032, 0.29639, 0.015108, -2.477793, -0.012283, 2.774127, 0.603278, 0, 560),
    (-0.209579, 0.288401, 0.014877, -2.492133, -0.011976, 2.78048, 0.601285, 0, 420),
)

# Back up within the gap and retry at medium depth.
_SECOND_RETRY = (
    (-0.207809, 0.294933, 0.014622, -2.480407, -0.011866, 2.775287, 0.602658, 0, 440),
    (-0.207449, 0.312031, 0.014114, -2.477632, -0.012568, 2.789609, 0.603179, 0, 460),
    (-0.209141, 0.303705, 0.013893, -2.492913, -0.012285, 2.796567, 0.601075, 0, 450),
)

# Seat and withdraw, allowing extra travel after each obstructed push.
_SECOND_SHALLOW = (
    (-0.209811, 0.284594, 0.01431, -2.498954, -0.011463, 2.783499, 0.600058, 0, 510),
    (-0.21437, 0.084741, 0.020377, -2.507746, -0.003304, 2.592467, 0.594151, 0, 810),
)

_SECOND_MIDDLE = (
    (-0.210233, 0.298408, 0.013747, -2.502627, -0.012098, 2.800985, 0.599708, 0, 510),
    (-0.215665, 0.080091, 0.02085, -2.514256, -0.003205, 2.594327, 0.593254, 0, 810),
)

# Reach the deep setting inside the gap before finishing.
_SECOND_DEEP = (
    (-0.207847, 0.310079, 0.014067, -2.481216, -0.012506, 2.791241, 0.602693, 0, 430),
    (-0.207492, 0.32591, 0.013577, -2.478399, -0.013134, 2.804254, 0.603163, 0, 480),
    (-0.210495, 0.311919, 0.013234, -2.504619, -0.012715, 2.816488, 0.599548, 0, 510),
    (-0.216829, 0.0766, 0.021391, -2.51913, -0.003153, 2.59571, 0.592592, 0, 810),
)


_RETRY = (_FIRST_RETRY, _SECOND_RETRY)
_ADVANCE = (
    (_FIRST_SHALLOW, _FIRST_MIDDLE, _FIRST_DEEP),
    (_SECOND_SHALLOW, _SECOND_MIDDLE, _SECOND_DEEP),
)


class Policy:
    """Advance one depth after each resisted push, up to the deepest setting.

    decisions stores one index per channel (0 shallow, 1 middle, 2 deep).
    probe_steps records the one-based command numbers used for the decisions.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.path = _START
        self.step = self.attempt = 0
        self.decisions = []
        self.probe_steps = []

    def blocked(self, obs):
        history = obs.get("pad_history", [])
        if not history or "opposition_y_n" not in history[-1]:
            raise ValueError("Precision latch probes require --pad-monitor report or guard")
        return sum(history[-1]["opposition_y_n"]) > 2.0

    def act(self, obs):
        if self.step == len(self.path):
            stage = len(self.decisions)
            if stage == len(_ADVANCE):
                return "stop"
            resisted = self.blocked(obs)
            self.probe_steps.append(self.step)
            if resisted and self.attempt == 0:
                self.path += _RETRY[stage]
                self.attempt = 1
            else:
                depth = self.attempt + int(resisted)
                self.path += _ADVANCE[stage][depth]
                self.decisions.append(depth)
                self.attempt = 0
        self.step += 1
        return list(self.path[self.step - 1])


class NormalOnly(Policy):
    """Use only the change in measured normal force across a push."""

    def blocked(self, obs):
        before, after = obs["pad_history"][-2:]
        return sum(after["normal_n"]) - sum(before["normal_n"]) > 0.9


class RepeatFirst(Policy):
    """Measure only the first channel and assume both depths are the same."""

    def blocked(self, obs):
        if self.decisions:
            return self.decisions[0] > self.attempt
        return super().blocked(obs)


class Reversed(Policy):
    """Interpret measured opposition as clearance."""

    def blocked(self, obs):
        return not super().blocked(obs)


class Fixed(Policy):
    """Prescribe both settings independently without using any observations."""

    def __init__(self, first=0, second=0):
        self.choices = (first, second)
        super().__init__()

    def blocked(self, obs):
        return self.choices[len(self.decisions)] > self.attempt


class FixedShallow(Fixed):
    def __init__(self):
        super().__init__(0, 0)


class FixedMiddle(Fixed):
    def __init__(self):
        super().__init__(1, 1)


class FixedDeep(Fixed):
    def __init__(self):
        super().__init__(2, 2)
