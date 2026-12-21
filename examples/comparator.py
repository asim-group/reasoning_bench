"""Direct Panda control for two mechanical depth gauges.

The table contains absolute joint targets calibrated offline, followed by
jaw aperture and duration in ms. The actor reads only both normal pad loads.
"""

# Close, press at center and move to the front measurement station.
_START = (
    (-0.198156, 0.179239, 0.019636, -2.371156, -0.00628, 2.550353, 0.611777, 0, 1250),
    (-0.197089, 0.293558, 0.017784, -2.37091, -0.011204, 2.664398, 0.615284, 0, 740),
    (-0.196001, 0.357444, 0.016187, -2.363264, -0.01386, 2.720629, 0.617211, 0, 660),
    (-0.192886, 0.376349, 0.01657, -2.32903, -0.014411, 2.705292, 0.620985, 0, 550),
)

# At each station, try 16.9 mm of depression and, if clear, 20.43 mm.
_FRONT = (
    (-0.192593, 0.390167, 0.016172, -2.326731, -0.014925, 2.71681, 0.621361, 0, 940),
    (-0.192394, 0.399259, 0.015904, -2.3251, -0.015253, 2.724271, 0.621602, 0, 920),
)
_CROSS = (
    (-0.19291, 0.376349, 0.016593, -2.32903, -0.01443, 2.705292, 0.620998, 0, 500),
    (-0.199299, 0.338727, 0.01586, -2.397068, -0.013348, 2.735723, 0.613322, 0, 620),
)
_REAR = (
    (-0.19899, 0.353184, 0.015435, -2.394715, -0.013915, 2.747826, 0.61374, 0, 940),
    (-0.198779, 0.362692, 0.015147, -2.393048, -0.014277, 2.755666, 0.614009, 0, 920),
)
_UNLOAD = ((-0.19933, 0.338728, 0.015889, -2.397068, -0.013372, 2.735723, 0.613339, 0, 500),)

# Slide at constant depth through one entrance, then withdraw vertically.
_MATCH = (
    (-0.195603, 0.279865, 0.00139, -2.502645, -0.001092, 2.78251, 0.592153, 0, 900),
    (-0.196032, 0.082399, 0.001963, -2.511003, -0.00031, 2.593402, 0.591587, 0, 760),
)
_DIFFERENT = (
    (-0.185965, 0.438317, 0.019974, -2.216284, -0.01811, 2.654456, 0.633523, 0, 1100),
    (-0.190147, 0.275928, 0.025369, -2.223884, -0.011543, 2.499696, 0.628907, 0, 760),
)


class Policy:
    """Compare two displacement intervals using the final 100 ms of fingertip load."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.path = _START + _FRONT[:1]
        self.step = self.probe = 0
        self.readings = []

    def resisted(self, obs):
        return sum(obs["pad_history"][-1]["normal_n"]) > 10

    def choose(self):
        return self.readings[0] == self.readings[1]

    def act(self, obs):
        if self.step == len(self.path):
            if len(self.readings) == 2:
                return "stop"
            blocked = self.resisted(obs)
            if not blocked and self.probe == 0:
                station = _REAR if self.readings else _FRONT
                self.path += station[1:]
                self.probe = 1
            else:
                self.readings.append(self.probe if blocked else 2)
                self.probe = 0
                if len(self.readings) == 1:
                    self.path += _CROSS + _REAR[:1]
                else:
                    self.path += _UNLOAD + (_MATCH if self.choose() else _DIFFERENT)
        self.step += 1
        return list(self.path[self.step - 1])


class Reversed(Policy):
    """Negative control using the same measurements and the opposite route."""

    def choose(self):
        return not super().choose()


class FixedRear(Policy):
    """Blind stroke through the rear entrance without either measurement."""

    def reset(self):
        self.path = _START[:3] + _MATCH
        self.step = 0

    def act(self, obs):
        if self.step == len(self.path):
            return "stop"
        self.step += 1
        return list(self.path[self.step - 1])
