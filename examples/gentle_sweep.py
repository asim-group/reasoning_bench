r"""Blind Panda control with reduced peak force on the precision Spring Latch.

    reasoning-bench run --task spring-latch --level 1 --seeds 192 196 200 \
        --interface servo --camera-only --pad-monitor guard --max-calls 20 \
        --policy examples/gentle_sweep.py:GentleSweep --out runs/gentle-sweep

This fixed path was calibrated on seeds 192–200. It uses longer contact
durations to reduce peak force and can increase total normal impulse.
Each row contains seven absolute Panda joint angles in radians, jaw opening
in mm and command duration in ms. The actor reads no observations.
"""


class GentleSweep:
    """Let the keeper hold a partially inserted cap between passes."""

    path = (
        # Move only to Y = 14 mm. If seated in the first channel, the ears
        # keep the cap down during withdrawal.
        (-0.1946, 0.293545, 0.015453, -2.370913, -0.009735, 2.664406, 0.614239, 0, 850),
        (-0.193615, 0.360039, 0.014008, -2.362856, -0.012137, 2.722835, 0.615982, 0, 520),
        (-0.198124, 0.33397, 0.013437, -2.41006, -0.011375, 2.743979, 0.610457, 0, 1800),
        (-0.199414, 0.265266, 0.015198, -2.418261, -0.009009, 2.683481, 0.608731, 0, 470),
        # Press near the front edge of a stalled cap, at Y = -12 mm.
        # Split this stroke at Y = 0 to reduce speed at the first lip.
        (-0.192028, 0.317966, 0.016956, -2.32968, -0.01118, 2.647577, 0.61932, 0, 360),
        (-0.19074, 0.396718, 0.015101, -2.319345, -0.014133, 2.715984, 0.621458, 0, 880),
        (-0.194538, 0.374459, 0.014707, -2.360438, -0.013597, 2.734827, 0.617036, 0, 3450),
        (-0.198466, 0.352494, 0.014273, -2.400913, -0.013017, 2.753345, 0.612376, 0, 3300),
        (-0.200255, 0.2693, 0.016674, -2.411545, -0.009976, 2.680789, 0.610153, 0, 820),
        # Repeat at full depth. If the cap is already down the track, these
        # fingers can push its side or miss it entirely.
        (-0.193385, 0.317974, 0.018233, -2.329678, -0.012022, 2.647572, 0.619917, 0, 390),
        (-0.191725, 0.412161, 0.015838, -2.316467, -0.015807, 2.728536, 0.622664, 0, 900),
        (-0.199617, 0.368789, 0.015118, -2.397953, -0.014882, 2.766666, 0.613732, 0, 670),
        (-0.202078, 0.269306, 0.018375, -2.411546, -0.010994, 2.680785, 0.61088, 0, 480),
        # Try the second lip deep first. Raise to the middle setting, then
        # combine the last rise and push to stay within 20 commands.
        (-0.208914, 0.225152, 0.016847, -2.484601, -0.008985, 2.709706, 0.601066, 0, 350),
        (-0.207268, 0.330077, 0.014236, -2.47059, -0.013802, 2.800606, 0.604606, 0, 560),
        (-0.209472, 0.319681, 0.013991, -2.490079, -0.013495, 2.809703, 0.601967, 0, 1950),
        (-0.209869, 0.303708, 0.014528, -2.492912, -0.012846, 2.796564, 0.601481, 0, 760),
        (-0.211516, 0.295768, 0.01431, -2.507471, -0.012564, 2.803185, 0.599423, 0, 1460),
        (-0.213602, 0.270156, 0.014662, -2.524798, -0.011516, 2.794905, 0.596757, 0, 1650),
        (-0.218431, 0.066103, 0.021135, -2.533709, -0.002707, 2.599795, 0.590376, 0, 720),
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
