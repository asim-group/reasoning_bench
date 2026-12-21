"""Observe solver contacts at the two lugs during insertion and spring return."""

import mujoco as mj
import numpy as np

from .bayonet_load import AXIAL_LIMIT, GUIDE_WINDOW_MS, PROFILE, YAW_LIMIT, LoadGauge


class GuideGauge:
    """Signed reaction on the two pins in the sliding and turning axes."""

    def __init__(self, m):
        self.guides = {
            i for i in range(m.ngeom) if m.geom(i).name.startswith(("gate", "ledge", "cover"))
        }
        self.window = round(GUIDE_WINDOW_MS / (1000 * m.opt.timestep))
        self.history = [(0.0, 0.0)] * self.window
        self.index = 0
        self.axial = self.yaw = 0.0
        self.total_z = self.total_yaw = 0.0
        self.peak_z = self.peak_yaw = 0.0
        self.axis = m.body("plug").pos[:2].copy()

    def contact(self, c, lug, wrench):
        # mj_contactForce reports the wrench on geom[1] in the contact frame.
        # Include the contact moment and transport the force to the plug axis.
        sign = 1 if c.geom[1] == lug else -1
        force, moment = wrench.reshape(2, 3) @ c.frame.reshape(3, 3)
        x, y = c.pos[:2] - self.axis
        self.axial += sign * force[2]
        self.yaw += sign * (x * force[1] - y * force[0] + moment[2])

    def step(self):
        old_z, old_yaw = self.history[self.index]
        self.total_z += self.axial - old_z
        self.total_yaw += self.yaw - old_yaw
        self.history[self.index] = self.axial, self.yaw
        self.index = (self.index + 1) % self.window
        self.axial = self.yaw = 0.0
        self.peak_z = max(self.peak_z, abs(self.total_z) / self.window)
        self.peak_yaw = max(self.peak_yaw, abs(self.total_yaw) / self.window)
        if self.peak_z > AXIAL_LIMIT:
            return "guide_axial"
        if self.peak_yaw > YAW_LIMIT:
            return "guide_torque"
        return None

    def result(self):
        return {
            "window_ms": GUIDE_WINDOW_MS,
            "peak_axial_n": round(float(self.peak_z), 6),
            "peak_yaw_nm": round(float(self.peak_yaw), 6),
        }


class Lock:
    def __init__(self, t, observer, *, fragile=False, guide_limit=False):
        m = t.model
        self.observer = observer
        self.handle = m.geom("handle").id
        self.jaws = {m.body(f"jaw_{side}").id for side in ("left", "right")}
        self.lugs = {m.geom(f"lug{i}").id: i for i in range(2)}
        self.stops = {m.geom(f"wrong{i}").id for i in range(2)}
        self.decoys = {i for i in range(m.ngeom) if m.geom(i).name.startswith("decoy")}
        self.pockets = {m.geom(f"pocket{i}_{j}").id: i for i in range(2) for j in range(4)}
        self.wrench = np.empty(6)
        self.max_press = 0.0
        self.pressed = False
        self.seated = False
        self.loads = [0.0, 0.0]
        self.longest = self.hold = 0
        self.ms = t.dt * 1000
        self.gauge = LoadGauge(m, fragile=fragile) if t.design.sensor_profile == PROFILE else None
        self.guide = GuideGauge(m) if guide_limit else None

    def __call__(self, t):
        d, m = t.data, t.model
        self.max_press = max(self.max_press, -float(d.qpos[0]) * 1000)
        if self.gauge:
            self.gauge.begin()
        self.loads = [0.0, 0.0]
        for j, (a, b) in enumerate(d.contact.geom):
            if m.geom_contype[b] == 16:
                a, b = b, a
            if m.geom_contype[a] == 16:
                if b != self.handle or m.geom_bodyid[a] not in self.jaws:
                    t.error = t.error or "fixture_contact"
                elif t.force > 0.1 and -d.qpos[0] >= 0.0105:
                    self.pressed = True
                continue
            if b in self.lugs:
                a, b = b, a
            if a not in self.lugs:
                continue
            if b in self.stops:
                t.error = t.error or "wrong_stop"
            if b in self.decoys:
                mj.mj_contactForce(m, d, j, self.wrench)
                if self.wrench[0] > 0.05:
                    t.error = t.error or "wrong_pocket"
            i = self.lugs[a]
            if self.gauge:
                self.gauge.contact(t, j, a, b, i)
                if self.guide and b in self.guide.guides:
                    self.guide.contact(d.contact[j], a, self.gauge.wrench)
                if b in self.gauge.faces:
                    self.loads[i] += float(self.gauge.wrench[0])
                continue
            if self.pockets.get(b) == i:
                mj.mj_contactForce(m, d, j, self.wrench)
                self.loads[i] += float(self.wrench[0])
        if self.guide:
            error = self.guide.step()
            if error:
                t.error = t.error or error
        self.seated = self.pressed and min(self.loads) > 0.05 and t.arm.tip(d)[2] >= 0.180
        if self.gauge:
            self.seated = self.gauge.check(t) and self.seated
        if self.seated and t.success():
            self.hold += 1
            self.longest = max(self.longest, self.hold)
        else:
            self.hold = 0
        if self.observer:
            self.observer(t)

    def result(self):
        return {
            "pressed": self.pressed,
            "peak_travel_mm": round(self.max_press, 5),
            "pocket_normal_n": [round(f, 5) for f in self.loads],
            "longest_hold_ms": round(self.longest * self.ms, 4),
            **({"load": self.gauge.result()} if self.gauge else {}),
            **({"guide": self.guide.result()} if self.guide else {}),
        }
