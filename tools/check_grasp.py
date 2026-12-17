"""Measure a Panda pick-and-place and repeat it with slippery fingertips."""

import json
from contextlib import closing
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from balance.control import BalanceTrial
from balance.layout import Layout

from reasoning_bench.presets import PANDA, PRESETS


def grasp(friction=None):
    """Run the exact same 300 g placement while changing pad friction only."""
    robot = ET.parse(PANDA)
    limits = [robot.find(f"joint[@name='panda_joint{i}']/limit") for i in range(1, 8)]
    limits.extend(robot.find(f"joint[@name='panda_finger_joint{i}']/limit") for i in (1, 2))
    velocity_limits = np.array([float(j.get("velocity")) for j in limits])
    force_limits = np.array([float(j.get("effort")) for j in limits])
    layout = Layout(1, (0.30, 0.10, 0.20))
    with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
        m, d = trial.model, trial.data
        pads = sorted(trial.hand.pads)
        if friction is not None:
            m.geom_friction[pads, 0] = friction
        peak_speed = np.zeros(9)
        peak_effort = np.zeros(9)
        max_height = 0.0
        carry = []
        first_touch = release = first_free = None
        loaded = False
        # Sample after every integration step without changing the controls.
        step = trial._tick

        def measure():
            nonlocal max_height, first_touch, release, loaded, first_free
            free = trial.brake is None
            step()
            if free and first_free is None:
                first_free = trial.ticks
            np.maximum(peak_speed, abs(d.qvel[-9:]), out=peak_speed)
            np.maximum(peak_effort, abs(d.actuator_force[-9:]), out=peak_effort)
            height = trial.cubes[0].xpos[2]
            max_height = max(max_height, height)
            grip = trial._gripped(0)
            if grip and first_touch is None:
                first_touch = round(d.time, 3)
            if loaded and not grip:
                release = round(d.time, 3)
            loaded = grip
            if grip and height > 0.3:
                carry.append(trial.pad_forces())

        trial._tick = measure
        trial.step("place 0 80")
        contact = trial.contact_tick
        return {
            "friction": float(m.geom_friction[pads[0], 0]),
            "outcome": trial.reason,
            "first_bilateral_contact_s": first_touch,
            "last_release_s": release,
            "first_loaded_mat_contact_s": round(contact * m.opt.timestep, 3) if contact else None,
            "first_free_step_s": round(first_free * m.opt.timestep, 3) if first_free else None,
            "brake_latency_ms": round((first_free - contact) * m.opt.timestep * 1000, 3)
            if first_free and contact
            else None,
            "max_weight_center_height_mm": round(float(max_height) * 1000, 3),
            "mean_forces_above_300mm_n": np.mean(carry, axis=0).round(3).tolist()
            if carry
            else None,
            "peak_joint_velocity_rad_s": peak_speed[:7].round(5).tolist(),
            "peak_finger_velocity_m_s": peak_speed[7:].round(5).tolist(),
            "peak_joint_torque_nm": peak_effort[:7].round(3).tolist(),
            "peak_finger_drive_n": peak_effort[7:].round(3).tolist(),
            "within_urdf_limits": bool(
                np.all(peak_speed <= velocity_limits) and np.all(peak_effort <= force_limits)
            ),
            "seconds": round(d.time, 3),
            "welds": int(np.count_nonzero(m.eq_type == mj.mjtEq.mjEQ_WELD)),
            "mocap_bodies": m.nmocap,
        }


if __name__ == "__main__":
    print(
        json.dumps(
            {"mujoco": mj.__version__, "normal": grasp(), "low_friction": grasp(0.01)}, indent=2
        )
    )
