r"""Open-loop control for the two covered three-depth Spring Latch channels.

    reasoning-bench run --task spring-latch --level 1 --seeds 192 196 200 \
        --interface servo --camera-only --pad-monitor guard --max-calls 20 \
        --policy examples/precision_sweep.py:BlindSweep --out runs/precision-sweep

This control tests how far passive contact and sliding can take a blind policy.
The fixture is known. Every layout receives the same 20 offline motor targets,
each with seven absolute angles in radians, aperture in mm and duration in ms.
"""


class BlindSweep:
    """Issue a single trajectory regardless of the observation."""

    path = (
        # Sweep at shallow depth. A blocked cap slips out from under the pads.
        (-0.1946, 0.293545, 0.015453, -2.370913, -0.009735, 2.664406, 0.614239, 0, 940),
        (-0.193615, 0.360039, 0.014008, -2.362856, -0.012137, 2.722835, 0.615982, 0, 660),
        (-0.204952, 0.297286, 0.012557, -2.476166, -0.01022, 2.773412, 0.601988, 0, 920),
        (-0.206269, 0.225141, 0.014389, -2.484604, -0.007674, 2.709711, 0.600125, 0, 540),
        # Catch the front edge of a stalled cap with a medium press at Y = -12 mm.
        (-0.193248, 0.317974, 0.018104, -2.329678, -0.011937, 2.647573, 0.619857, 0, 800),
        (-0.191851, 0.398007, 0.01609, -2.319113, -0.01514, 2.717031, 0.622176, 0, 680),
        (-0.19965, 0.353853, 0.015309, -2.400676, -0.014051, 2.754457, 0.61312, 0, 750),
        (-0.201613, 0.269306, 0.017941, -2.411543, -0.010734, 2.680785, 0.610694, 0, 550),
        # Repeat at full depth. Caps already in the gap are beyond the press.
        (-0.194697, 0.317982, 0.019468, -2.329676, -0.012836, 2.647567, 0.620494, 0, 660),
        (-0.192925, 0.41217, 0.016911, -2.316463, -0.016878, 2.728528, 0.623427, 0, 680),
        (-0.200855, 0.368797, 0.016204, -2.39795, -0.015951, 2.76666, 0.614501, 0, 750),
        (-0.203493, 0.269314, 0.019694, -2.411544, -0.011783, 2.68078, 0.611444, 0, 550),
        # Try the second lip deep first. Raise the hand in stages while pushing.
        # Once the ears are seated, the cap stays below subsequent strokes.
        (-0.210375, 0.225158, 0.018204, -2.484599, -0.009709, 2.709703, 0.601586, 0, 500),
        (-0.208596, 0.330084, 0.015383, -2.470587, -0.014914, 2.8006, 0.605411, 0, 620),
        (-0.210809, 0.319688, 0.015142, -2.490076, -0.014605, 2.809697, 0.602772, 0, 540),
        (-0.211239, 0.303715, 0.015723, -2.492909, -0.013903, 2.796558, 0.602246, 0, 490),
        (-0.212894, 0.295774, 0.01551, -2.507469, -0.013617, 2.80318, 0.600185, 0, 540),
        (-0.21334, 0.278277, 0.016127, -2.510284, -0.012811, 2.7885, 0.599585, 0, 490),
        (-0.214976, 0.270162, 0.015873, -2.524796, -0.012467, 2.794901, 0.597445, 0, 510),
        (-0.220204, 0.066105, 0.022881, -2.533709, -0.002931, 2.599795, 0.590536, 0, 790),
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
