r"""Blind Panda sweeps for the covered two-gauge Spring Latch.

    reasoning-bench run --task spring-latch --level 1 --seeds 224 225 226 227 228 229 \
        --interface servo --camera-only --pad-monitor guard --max-calls 20 \
        --policy examples/comparator_sweep.py:BlindSweep --out runs/comparator-sweep

This adversarial baseline uses passive slip to turn an asymmetry between stops
into a lateral shift of the cap. A grip near its edge catches only sufficiently
shifted caps. The same commands therefore need not produce the same route.

All positions were calibrated offline on this fixture. Rows specify seven
absolute Panda joint angles in radians, jaw opening in mm and duration in ms.
There is no online IK, sensor input or seed selection. The evaluator may stop
early on success or entry into the wrong bin.
"""


class BlindSweep:
    """Two depth thresholds catch mismatches with the deeper stop at the front."""

    path = (
        # Press 21.6 mm at center. Sweep to Y +15.4 then back to −1.2 mm.
        (-0.1946, 0.293545, 0.015453, -2.370913, -0.009735, 2.664406, 0.614239, 0, 1200),
        (-0.193252, 0.383944, 0.013473, -2.358732, -0.012992, 2.742614, 0.61661, 0, 700),
        (-0.198346, 0.35615, 0.012937, -2.41053, -0.012316, 2.766626, 0.610638, 0, 1400),
        (-0.192912, 0.386134, 0.013555, -2.354648, -0.013082, 2.740719, 0.617087, 0, 1400),
        # Ease to 18.5 mm. Sweep to Y +12.8 then back to −2.2 mm.
        (-0.193075, 0.377978, 0.013772, -2.356128, -0.012823, 2.734043, 0.616896, 0, 500),
        (-0.197644, 0.352389, 0.013264, -2.403357, -0.012163, 2.755692, 0.611472, 0, 1400),
        (-0.1928, 0.379821, 0.013846, -2.352723, -0.012905, 2.73248, 0.617297, 0, 1400),
        # Lift away from the cap.
        (-0.194443, 0.298008, 0.016035, -2.363403, -0.010191, 2.661354, 0.615321, 0, 610),
        # Regrip at Y −31 mm. Only caps shifted sufficiently toward −Y
        # are under the pads. Pull these into the front bin.
        (-0.186488, 0.357052, 0.017668, -2.26305, -0.012394, 2.620018, 0.62621, 0, 600),
        (-0.185482, 0.41672, 0.016251, -2.255633, -0.014544, 2.672262, 0.627748, 0, 600),
        (-0.177114, 0.476309, 0.017131, -2.146736, -0.015845, 2.622932, 0.63727, 0, 960),
        (-0.178195, 0.420181, 0.018569, -2.154018, -0.014092, 2.57409, 0.63604, 0, 650),
        # Sweep any remaining cap into the rear bin.
        (-0.195702, 0.29355, 0.016486, -2.370912, -0.010386, 2.664403, 0.614702, 0, 800),
        (-0.194694, 0.357436, 0.015006, -2.363267, -0.012848, 2.720635, 0.616488, 0, 600),
        (-0.209952, 0.274814, 0.013053, -2.511698, -0.010188, 2.786474, 0.597562, 0, 980),
        (-0.2113, 0.203559, 0.014961, -2.519847, -0.007447, 2.723374, 0.595555, 0, 710),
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


class SingleSweep(BlindSweep):
    """Use only the 18.5 mm threshold to select a shallow rear stop."""

    path = (
        # A single sweep at 18.5 mm ends at Y −1.2 mm.
        (-0.1946, 0.293545, 0.015453, -2.370913, -0.009735, 2.664406, 0.614239, 0, 1200),
        (-0.193377, 0.375767, 0.013657, -2.360212, -0.0127, 2.735918, 0.616395, 0, 700),
        (-0.19843, 0.347678, 0.013091, -2.41204, -0.011967, 2.759666, 0.61038, 0, 1400),
        (-0.193047, 0.377978, 0.013747, -2.356128, -0.0128, 2.734044, 0.616879, 0, 1400),
        # Apply the same off-center regrip, followed by a central push.
        (-0.194688, 0.295978, 0.015933, -2.366821, -0.010086, 2.662743, 0.614903, 0, 610),
        (-0.186459, 0.357052, 0.01764, -2.26305, -0.012374, 2.620018, 0.626196, 0, 600),
        (-0.185455, 0.41672, 0.016226, -2.255633, -0.014521, 2.672262, 0.627732, 0, 600),
        (-0.177088, 0.476309, 0.017106, -2.146737, -0.015822, 2.622932, 0.637254, 0, 960),
        (-0.178167, 0.420181, 0.018542, -2.154018, -0.014071, 2.57409, 0.636026, 0, 650),
        (-0.195671, 0.29355, 0.016457, -2.370912, -0.010367, 2.664403, 0.614689, 0, 800),
        (-0.194665, 0.357436, 0.014979, -2.363267, -0.012825, 2.720635, 0.616472, 0, 600),
        (-0.209626, 0.276265, 0.013065, -2.509112, -0.010217, 2.785337, 0.597917, 0, 980),
        (-0.210972, 0.205157, 0.014965, -2.51725, -0.00749, 2.722374, 0.595919, 0, 710),
    )
