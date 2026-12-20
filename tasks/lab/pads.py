"""Passive estimates of the reaction on each rubber fingertip from MuJoCo contacts."""

import numpy as np


class PadFeedback:
    def __init__(self, model, dt, *, moment_data=None):
        self.dt = dt
        self.index = {model.geom("pad_left").id: 0, model.geom("pad_right").id: 1}
        self.window = np.zeros((round(0.100 / dt), 2, 2))
        self.data = moment_data
        self.moment = np.zeros(len(self.window))
        self.impulse = np.zeros(2)
        self.history = []
        self.count = 0

    def begin_command(self):
        self.impulse.fill(0)
        self.count = 0

    def begin_step(self):
        self.slot = self.count % len(self.window)
        self.current = self.window[self.slot]
        self.current.fill(0)
        self.moment[self.slot] = 0.0
        self.count += 1

    def contact(self, contact, wrench):
        # The contact basis rotates the world frame into contact coordinates.
        # Positive load means the object pulls the pad down, against gravity compensation.
        for geom, sign in zip(contact.geom, (1, -1), strict=True):
            pad = self.index.get(geom)
            if pad is None:
                continue
            self.impulse[pad] += float(wrench[0]) * self.dt
            self.current[pad, 0] += wrench[0]
            self.current[pad, 1] += sign * (wrench[:3] @ contact.frame.reshape(3, 3)[:, 2])
            if self.data is not None:
                # The true reaction includes tangential traction, the offset of
                # normal pressure on each pad and torsional contact friction.
                a, b = self.index
                pos = self.data.geom_xpos
                arm = contact.pos - (pos[a] + pos[b]) / 2
                basis = contact.frame.reshape(3, 3)
                force = wrench[:3] @ basis
                self.moment[self.slot] -= sign * (
                    arm[2] * force[0] - arm[0] * force[2] + wrench[3:] @ basis[:, 1]
                )

    def finish_command(self):
        count = min(self.count, len(self.window))
        mean = self.window[:count].mean(axis=0) if count else np.zeros((2, 2))
        self.history.append(
            {
                "normal_n": mean[:, 0].round(3).tolist(),
                "downward_n": mean[:, 1].round(3).tolist(),
                "normal_impulse_ns": self.impulse.round(5).tolist(),
            }
        )
        if self.data is not None:
            mean_y = float(self.moment[:count].mean()) if count else 0.0
            self.history[-1]["moment_y_nm"] = round(mean_y, 5)
