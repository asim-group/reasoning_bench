"""Refine only the first 100 ms of post-probe travel from a common state."""

import json
from contextlib import closing

import mujoco as mj
import numpy as np
from balance.control import BalanceTrial
from balance.layout import pair

from reasoning_bench.presets import PRESETS


def play(member, substeps):
    dt = 0.002 / substeps
    with closing(BalanceTrial(pair(0, level=4)[member], arm=PRESETS["panda"])) as t:
        t.step("probe 2 250")
        m, d = t.model, t.data
        start = t.angle
        m.opt.timestep = dt
        wrench = np.zeros(6)
        cube = t.cube_ids[2]
        mass = float(m.body("cube2").mass[0])
        v = d.joint("free2").qvel[:3]
        p0 = mass * v
        table = []
        totalimp = np.zeros(3)
        stop = m.geom("stop_right").id
        max_residual = 0.0
        for _ in range(50):
            next(t.withdrawal)
            t.hand.drive(d)
            for _i in range(substeps):
                old = mass * v
                mj.mj_step(m, d)
                step = np.zeros(3)
                total = largest = 0.0
                stopdepth = 0.0
                for k, contact in enumerate(d.contact):
                    if stop in contact.geom:
                        stopdepth = max(stopdepth, -contact.dist)
                    if cube not in contact.geom:
                        continue
                    assert t.mat in contact.geom
                    mj.mj_contactForce(m, d, k, wrench)
                    sign = 1 if contact.geom[1] == cube else -1
                    step += sign * (wrench[:3] @ contact.frame.reshape(3, 3))
                    total += wrench[0]
                    largest = max(largest, wrench[0])
                totalimp += dt * step
                residual = mass * v - old - dt * (mass * m.opt.gravity + step)
                max_residual = max(max_residual, float(np.linalg.norm(residual)))
                table.append(
                    [
                        t.angle,
                        total,
                        largest,
                        t.stop_forces()[1],
                        1000 * stopdepth,
                        sum(t.pad_forces()),
                    ]
                )
        data = np.array(table)
        width = 10 * substeps
        avg = np.column_stack(
            [np.convolve(column, np.ones(width) / width, mode="valid") for column in data.T]
        )

        def r(x):
            return round(float(x), 6)

        return {
            "member": member,
            "dt_ms": dt * 1000,
            "start_deg": r(start),
            "max_angle_deg": r(data[:, 0].max()),
            "peak_total_n": r(data[:, 1].max()),
            "peak_ms": r((data[:, 1].argmax() + 1) * dt * 1000),
            "peak_point_n": r(data[:, 2].max()),
            "peak_stop_n": r(data[:, 3].max()),
            "max_stop_depth_mm": r(data[:, 4].max()),
            "peak_pad_n": r(data[:, 5].max()),
            "mat_20ms_n": r(avg[:, 1].max()),
            "stop_20ms_n": r(avg[:, 3].max()),
            "mat_ns": r(dt * data[:, 1].sum()),
            "stop_ns": r(dt * data[:, 3].sum()),
            "mat_impulse_world_ns": totalimp.round(7).tolist(),
            "cube_momentum_delta_ns": (mass * v - p0).round(7).tolist(),
            "linear_balance_error_ns": float(
                np.linalg.norm(mass * v - p0 - totalimp - 0.1 * mass * m.opt.gravity)
            ),
            "max_step_residual_ns": max_residual,
            "warnings": int(d.warning.number.sum()),
        }


if __name__ == "__main__":
    rows = [play(member, n) for member in (0, 1) for n in (1, 2, 4, 8, 16)]
    print(json.dumps(rows, indent=2, allow_nan=False))
