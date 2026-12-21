"""Direct Panda control of two covered Spring Latch channels using fingertip loads.

    reasoning-bench run --task spring-latch --level 1 --seeds 160 161 162 163 \
        --interface servo --camera-only --pad-monitor report \
        --policy examples/double_keeper.py:Policy --max-calls 20 --out runs/two-lips

The hand starts above the standard Lab fixture. Every row is an offline
calibration of seven absolute joint angles (rad), jaw aperture (mm) and
duration (ms). Runtime decisions use only the last measured pad forces.
"""

# Close, press 13 mm, then test the first entrance with a 10.5 mm push.
_START = (
    (-0.198156, 0.179239, 0.019636, -2.371156, -0.00628, 2.550353, 0.611777, 0, 1250),
    (-0.197089, 0.293558, 0.017784, -2.37091, -0.011204, 2.664398, 0.615284, 0, 740),
    (-0.195934, 0.361358, 0.016087, -2.362643, -0.014022, 2.723921, 0.61733, 0, 660),
    (-0.199334, 0.341805, 0.015683, -2.398117, -0.013444, 2.739851, 0.613214, 0, 510),
)

# Cross the first channel at the current depth, or back off and depress
# the cap 10 mm farther first. Return to the shallow depth in the 5 mm gap
# and test the second lip. Some finger slip is expected at each obstruction.
_FIRST_CLEAR = (
    (-0.207342, 0.298713, 0.014662, -2.475942, -0.012025, 2.7746, 0.603292, 0, 850),
    (-0.208887, 0.290736, 0.014432, -2.490287, -0.011724, 2.780972, 0.601308, 0, 390),
)
_FIRST_BLOCKED = (
    (-0.197232, 0.353886, 0.015951, -2.37621, -0.013817, 2.73002, 0.615792, 0, 500),
    (-0.196662, 0.38043, 0.015171, -2.371575, -0.014829, 2.751927, 0.616539, 0, 520),
    (-0.207096, 0.32721, 0.014122, -2.471114, -0.013483, 2.798265, 0.604371, 0, 850),
    (-0.207785, 0.298715, 0.015054, -2.475941, -0.012347, 2.774598, 0.603525, 0, 520),
    (-0.209333, 0.290738, 0.014826, -2.490286, -0.012045, 2.78097, 0.601539, 0, 390),
)

# Seat and withdraw. If blocked, retreat 3.6 mm first to unload the lip.
_SECOND_CLEAR = (
    (-0.209808, 0.286034, 0.014291, -2.498733, -0.011542, 2.784717, 0.600116, 0, 510),
    (-0.214441, 0.084741, 0.020447, -2.507746, -0.003316, 2.592467, 0.594159, 0, 800),
)
_SECOND_BLOCKED = (
    (-0.207627, 0.29726, 0.014625, -2.478555, -0.011975, 2.775761, 0.602937, 0, 450),
    (-0.207021, 0.325813, 0.013773, -2.473722, -0.013141, 2.799478, 0.603806, 0, 510),
    (-0.209849, 0.312433, 0.013444, -2.498702, -0.012734, 2.811084, 0.600387, 0, 510),
    (-0.215999, 0.081255, 0.021379, -2.512629, -0.003332, 2.593864, 0.593552, 0, 800),
)

_BRANCHES = ((_FIRST_CLEAR, _FIRST_BLOCKED), (_SECOND_CLEAR, _SECOND_BLOCKED))


class Policy:
    """Probe each lip independently and choose the deeper path on resistance."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.decisions = []
        self.path = _START

    def blocked(self, obs):
        history = obs.get("pad_history", [])
        if not history or "opposition_y_n" not in history[-1]:
            raise ValueError("Two-stage latch probes require --pad-monitor report or guard")
        return sum(history[-1]["opposition_y_n"]) > 2.0

    def act(self, obs):
        if self.step == len(self.path):
            if len(self.decisions) == len(_BRANCHES):
                return "stop"
            deep = self.blocked(obs)
            self.path += _BRANCHES[len(self.decisions)][deep]
            self.decisions.append(deep)
        self.step += 1
        return list(self.path[self.step - 1])


class RepeatFirst(Policy):
    """Reuse the first probe's result for both channels."""

    def blocked(self, obs):
        return self.decisions[0] if self.decisions else super().blocked(obs)


class Reversed(Policy):
    """Reverse both interpretations of resistance."""

    def blocked(self, obs):
        return not super().blocked(obs)


class NormalOnly(Policy):
    """Use only the change in normal force across each short push."""

    def blocked(self, obs):
        before, after = obs["pad_history"][-2:]
        return sum(after["normal_n"]) - sum(before["normal_n"]) > 1.0


class _Fixed(Policy):
    def blocked(self, obs):
        return self.choices[len(self.decisions)]


class FixedShallow(_Fixed):
    choices = (False, False)


class ShallowDeep(_Fixed):
    choices = (False, True)


class DeepShallow(_Fixed):
    choices = (True, False)


class FixedDeep(_Fixed):
    choices = (True, True)


class BlindSweep:
    """A fixed sequence exploiting slip and contact geometry at both lips.

    The first shallow sweep slips off a blocked cap. A deep press at Y = -12
    catches only that stalled cap by its edge. At the second lip, a deep pass
    precedes a shallow pass. A cap already seated deep sits below the fingers
    during the shallow pass. No observation is read at any point.
    """

    path = _START[:3] + (
        (-0.207402, 0.298712, 0.014714, -2.475943, -0.012068, 2.7746, 0.603322, 0, 900),
        (-0.20899, 0.225151, 0.016918, -2.484602, -0.009023, 2.709706, 0.601094, 0, 540),
        (-0.195811, 0.31799, 0.020516, -2.329674, -0.013527, 2.647563, 0.620985, 0, 780),
        (-0.193996, 0.409596, 0.017897, -2.31696, -0.017672, 2.72644, 0.623991, 0, 710),
        (-0.201943, 0.366081, 0.017192, -2.398461, -0.01671, 2.764444, 0.615044, 0, 770),
        (-0.204628, 0.269321, 0.020753, -2.411542, -0.012417, 2.680777, 0.611897, 0, 610),
        (-0.211548, 0.225163, 0.019294, -2.484598, -0.010291, 2.7097, 0.602003, 0, 450),
        (-0.209719, 0.327221, 0.016393, -2.471113, -0.015656, 2.798255, 0.605944, 0, 620),
        (-0.21212, 0.315914, 0.016129, -2.492227, -0.015307, 2.808067, 0.603073, 0, 540),
        (-0.215114, 0.212167, 0.020157, -2.505861, -0.010326, 2.717966, 0.599402, 0, 530),
        (-0.2137, 0.221169, 0.020546, -2.491153, -0.010827, 2.712255, 0.601589, 0, 350),
        (-0.212335, 0.295105, 0.018356, -2.482464, -0.014992, 2.777485, 0.604636, 0, 550),
        (-0.21395, 0.286959, 0.018133, -2.497103, -0.014662, 2.783982, 0.602575, 0, 500),
        (-0.219816, 0.085914, 0.025924, -2.506115, -0.004258, 2.591997, 0.595042, 0, 760),
    )

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0

    def act(self, obs):
        if self.step >= len(self.path):
            return "stop"
        self.step += 1
        return list(self.path[self.step - 1])


class BlindRegrip(BlindSweep):
    """Fixed two-pass pickup that bypasses the front bar in 20 commands.

    Skip the high approach. Press deeply at Y = -4 instead of -12 and
    advance the stalled cap partway through the first lip. The lip holds
    it down while the fingers lift and re-engage at Y = 3. From there the
    original sweep can resume at Y = 12. All positions are in mm.
    """

    path = (
        BlindSweep.path[1:5]
        + (
            (-0.19797, 0.301689, 0.019934, -2.357232, -0.012758, 2.658831, 0.617763, 0, 780),
            (-0.196172, 0.394945, 0.01731, -2.34441, -0.017011, 2.739249, 0.620856, 0, 710),
            (-0.201239, 0.367509, 0.01684, -2.395784, -0.016378, 2.763199, 0.615094, 0, 770),
            (-0.203857, 0.27093, 0.020311, -2.408852, -0.012197, 2.679699, 0.612029, 0, 610),
            (-0.201407, 0.2875, 0.020819, -2.381118, -0.012956, 2.668525, 0.61549, 0, 380),
            (-0.199502, 0.382254, 0.018007, -2.368191, -0.017615, 2.750334, 0.618887, 0, 620),
        )
        + BlindSweep.path[7:]
    )


class BlindRim(BlindSweep):
    """Diagnose whether the raised guide cheeks themselves act as handles.

    The shallow sweep runs on the rear cheek. The next press at Y = -13 mm
    lands on the front cheek only if the cap stalled. Its forward motion can
    still brush a cap that cleared the first channel. The last two passes use
    the center of the cap. The controller reads no observations.
    """

    path = (
        (-0.200545, 0.147087, 0.017051, -2.418507, -0.004588, 2.565567, 0.605568, 0, 1250),
        (-0.199727, 0.265268, 0.015489, -2.418259, -0.009182, 2.68348, 0.608854, 0, 740),
        (-0.199022, 0.313864, 0.014426, -2.413003, -0.011052, 2.726814, 0.610213, 0, 660),
        (-0.210516, 0.250072, 0.012529, -2.524683, -0.008644, 2.774723, 0.595091, 0, 900),
        (-0.211351, 0.197167, 0.013758, -2.530217, -0.006696, 2.727357, 0.593669, 0, 540),
        (-0.194214, 0.320025, 0.019335, -2.326211, -0.012794, 2.646146, 0.620793, 0, 780),
        (-0.192894, 0.390951, 0.017436, -2.317213, -0.015817, 2.708063, 0.622978, 0, 710),
        (-0.200451, 0.347356, 0.016658, -2.396911, -0.014652, 2.744184, 0.614121, 0, 770),
        (-0.202242, 0.272539, 0.01908, -2.406157, -0.011499, 2.678622, 0.61182, 0, 610),
        (-0.209599, 0.225154, 0.017484, -2.4846, -0.009325, 2.709704, 0.60131, 0, 450),
        (-0.207942, 0.327212, 0.014854, -2.471117, -0.014187, 2.798263, 0.604881, 0, 620),
        (-0.210069, 0.317119, 0.014614, -2.489964, -0.013879, 2.807022, 0.602324, 0, 540),
        (-0.212771, 0.213557, 0.018247, -2.50358, -0.009389, 2.717086, 0.599016, 0, 530),
        (-0.211897, 0.21916, 0.018495, -2.494428, -0.009686, 2.713533, 0.600366, 0, 350),
        (-0.210669, 0.293281, 0.016518, -2.485728, -0.013462, 2.778941, 0.603129, 0, 550),
        (-0.212276, 0.285142, 0.016286, -2.50035, -0.013138, 2.785428, 0.601064, 0, 500),
        (-0.217568, 0.083584, 0.023319, -2.509374, -0.003732, 2.592933, 0.594253, 0, 760),
    )
