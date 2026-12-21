"""Cross-step replay and fixed-view, visually inspectable physics evidence."""

import io
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .catalog import build
from .core import Trial, frame_workbench
from .experiment import dump, picture, run, telemetry
from .optics import capture


def _contact_strip(trial, history, file, inspection, impacts=None):
    """Magnify hand contact and individual workpiece impacts in a scratch state."""
    times = np.array([s[0] for s in history])
    loaded = [i for i, s in enumerate(history) if s[1] > 0.1]
    if not loaded:
        return
    anchors = [(loaded[0], "First load", None), (loaded[-1], "Last load", None)]
    impact = next((i for i, s in enumerate(history) if i > loaded[0] and s[4] is not None), None)
    if impacts:
        for lane, (k, peak) in sorted(impacts.items(), key=lambda item: item[1][0]):
            anchors.append((k, lane.capitalize(), peak))
            if inspection:
                anchors.append((k, lane.capitalize() + " reverse", peak))
    elif impact is not None:
        anchors.append((impact, "Part contact", None))
        if inspection:
            anchors.append((impact, "Reverse", None))
    size = 336
    offsets = (-0.02, 0, 0.02, 0.08, 0.20) if inspection else (-0.02, 0, 0.06, 0.20)
    out = Image.new("RGB", (len(offsets) * size, len(anchors) * (size + 28)), (17, 28, 40))
    draw = ImageDraw.Draw(out)
    d = mj.MjData(trial.model)
    with mj.Renderer(trial.model, height=size, width=size) as renderer:
        for i, (k, label, peak) in enumerate(anchors):
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = history[k][4] if i >= 2 else history[k][2]
            cam.distance = 0.268
            # Elevated front and rear views clear raised guide rails. A side
            # view of the interface is useful for seating a long beam.
            low_part = cam.lookat[2] < 0.05
            if peak is not None:
                # The low profile camera can hide either collision behind a rail.
                cam.azimuth, cam.elevation = (
                    (-103, -38) if label.endswith("reverse") else (103, -40)
                )
                cam.distance = 0.184
            else:
                cam.azimuth = ((112, -98, 109, -111) if low_part else (69, -91, 14, -166))[i]
                cam.elevation = ((-37, -37, -35, -44) if low_part else (-28, -7, -14, -21))[i]
            for j, delta in enumerate(offsets):
                idx = int(np.argmin(abs(times - times[k] - delta)))
                moment, force, _, qpos, _ = history[idx]
                d.qpos[:] = qpos
                mj.mj_forward(trial.model, d)
                frame_workbench(renderer, d, cam)
                x, y = j * size, i * (size + 28)
                sensor = (
                    f"Hand {force:.2f} N"
                    if peak is None
                    else (
                        f"Pucks {peak:.2f} N"
                        if delta == 0
                        else f"{(moment - times[k]) * 1000:+.1f} ms"
                    )
                )
                draw.text(
                    (x + 8, y + 6),
                    f"{label}    {moment:.4f} s    {sensor}",
                    fill="white",
                    font_size=14,
                )
                out.paste(Image.fromarray(capture(renderer)), (x, y + 28))
    out.save(file)


def _passages(trial, history, file):
    """Capture each observed crossing at the actual gate, from the leading side."""
    openings = trial.initial.get("openings_mm")
    if not openings:
        return
    j = trial.model.body("blue").jntadr[0]
    x_index = trial.model.jnt_qposadr[j]
    positions = np.array([s[3][x_index] for s in history]) * 1000
    crossings = []
    for x, y in openings:
        hits = np.flatnonzero(np.diff(positions > x))
        if hits.size:
            crossings.append((int(hits[0]), x, y))
    if not crossings:
        return
    size = 320
    times = np.asarray([s[0] for s in history])
    out = Image.new("RGB", (size * 5, (size + 28) * len(crossings)), (17, 28, 40))
    draw = ImageDraw.Draw(out)
    data = mj.MjData(trial.model)
    with mj.Renderer(trial.model, height=size, width=size) as renderer:
        for i, (k, x, y) in enumerate(sorted(crossings)):
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = (x / 1000, y / 1000, 0.012)
            # A shallow view sees between the palm and the tile. The lens
            # stays on this side of the next wall, 130 mm away.
            cam.distance, cam.elevation = 0.122, -9
            cam.azimuth = 180 if positions[k + 1] > positions[k] else 0
            m = trial.model
            posts = np.flatnonzero((m.geom_contype == 1) & np.isclose(m.geom_pos[:, 0], x / 1000))
            tile = np.flatnonzero(m.geom_contype == 2)
            hand = np.flatnonzero(m.geom_contype == 16)
            for col, delta in enumerate((-0.10, -0.05, 0, 0.05, 0.10)):
                index = int(np.argmin(abs(times - times[k] - delta)))
                moment, _, _, qpos, _ = history[index]
                data.qpos[:] = qpos
                mj.mj_forward(trial.model, data)

                def clearance(parts, posts=posts, m=m):
                    return (
                        min(
                            mj.mj_geomDistance(m, data, int(part), int(post), 1.0, None)
                            for post in posts
                            for part in parts
                        )
                        * 1000
                    )

                frame_workbench(renderer, data, cam)
                a, b = col * size, i * (size + 28)
                draw.text(
                    (a + 8, b + 6),
                    f"{moment:.3f} s   Gaps mm   Tile {clearance(tile):.1f}   Hand {clearance(hand):.1f}",
                    fill="white",
                    font_size=14,
                )
                out.paste(Image.fromarray(capture(renderer)), (a, b + 28))
    out.save(file)


def _transfers(trial, history, file):
    """Track the hand through sustained manipulation, including airborne transport."""
    events = []
    # Sliding often has brief losses of contact. Group samples for the camera
    # only, keeping every actual force measurement and zero-force frame.
    loaded = np.array([i for i, state in enumerate(history) if state[1] > 0.1])
    if loaded.size:
        times = np.array([history[i][0] for i in loaded])
        for group in np.split(loaded, np.flatnonzero(np.diff(times) > 0.08) + 1):
            start, end = group[0], min(group[-1] + 1, len(history) - 1)
            if history[end][0] - history[start][0] >= 0.05:
                events.append((start, end))
    if not events:
        return
    if len(events) > 5:
        events = [events[k] for k in np.linspace(0, len(events) - 1, 5, dtype=int)]
    size = 300
    out = Image.new("RGB", (5 * size, len(events) * (size + 28)), (17, 28, 40))
    draw = ImageDraw.Draw(out)
    data = mj.MjData(trial.model)
    with mj.Renderer(trial.model, height=size, width=size) as renderer:
        for i, (start, end) in enumerate(events):
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            high = max(state[2][2] for state in history[start:end]) > 0.10
            cam.distance, cam.elevation, cam.azimuth = (0.32, -14, 78) if high else (0.34, -45, 28)
            for j, k in enumerate(np.linspace(start, end - 1, 5, dtype=int)):
                moment, force, tip, qpos, _ = history[k]
                cam.lookat[:] = tip
                cam.lookat[2] -= 0.015
                data.qpos[:] = qpos
                mj.mj_forward(trial.model, data)
                frame_workbench(renderer, data, cam)
                x, y = j * size, i * (size + 28)
                draw.text(
                    (x + 8, y + 6),
                    f"{moment:.3f} s    {force:.2f} N    Z {tip[2] * 1000:.1f} mm",
                    fill="white",
                    font_size=14,
                )
                out.paste(Image.fromarray(capture(renderer)), (x, y + 28))
    out.save(file)
    _releases(trial, history, file.with_name("releases.png"), [end for _, end in events])


def _releases(trial, history, file, events):
    """Track each release from outside the closing axis."""
    times = np.array([s[0] for s in history])
    size = 332
    out = Image.new("RGB", (5 * size, len(events) * (size + 28)), (17, 28, 40))
    draw = ImageDraw.Draw(out)
    data = mj.MjData(trial.model)
    with mj.Renderer(trial.model, height=size, width=size) as renderer:
        for i, k in enumerate(events):
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = history[k][2]
            cam.lookat[2] -= 0.004
            # Look through the two fingertips, toward the centre of the table.
            cam.distance, cam.elevation = 0.165, -6
            cam.azimuth = -86 if cam.lookat[1] > 0 else 86
            for j, offset in enumerate((-0.02, 0.02, 0.18, 1.8, 1.8)):
                if j == 4:
                    # Check seating and withdrawal from the perpendicular side.
                    cam.azimuth, cam.elevation, cam.distance = 6, -13, 0.25
                idx = int(np.argmin(abs(times - times[k] - offset)))
                moment, force, _, qpos, _ = history[idx]
                data.qpos[:] = qpos
                mj.mj_forward(trial.model, data)
                frame_workbench(renderer, data, cam)
                x, y = j * size, i * (size + 28)
                draw.text(
                    (x + 8, y + 6),
                    f"{moment:.3f} s    {force:.2f} N    Jaw {qpos[-2:].sum() * 1000:.2f} mm",
                    fill="white",
                    font_size=14,
                )
                out.paste(Image.fromarray(capture(renderer)), (x, y + 28))
    out.save(file)


def sheet(design, actions, file, *, interface="hybrid", inspection=False):
    """Keep the live physics independent from the review cameras."""
    frames = []
    with closing(Trial(design)) as t:

        def add(label, camera):
            view = picture(t, camera, 368)
            frames.append((f"{label}    {t.data.time:.2f} s", Image.open(io.BytesIO(view))))

        if interface != "hybrid":
            t.budget *= max(map(len, design.skills.values()), default=1)
        add("Initial", "top")
        history = []
        step = t._step
        loose = t.model.geom_contype == 2
        impacts = {}
        lanes = {}
        if "rear_blue_mm" in t.initial:
            for name in ("rear", "front"):
                ids = frozenset(t.model.body(f"{name}_{color}").id for color in ("amber", "blue"))
                lanes[ids] = name
        wrench = np.zeros(6)

        def sample():
            # mj_step computes the constraint forces before advancing qpos.
            # Save the matching pre-integration pose for the impact camera.
            before = t.data.qpos.copy() if lanes else None
            step()
            d = t.data
            regular = t.ticks % round(0.002 / t.dt) == 0
            if not regular and not lanes:
                return
            impact = None
            peak = False
            if d.ncon:
                pairs = d.contact.geom
                hit = np.flatnonzero(loose[pairs[:, 0]] & loose[pairs[:, 1]])
                if hit.size:
                    impact = d.contact[hit[0]].pos.copy()
                    if lanes:
                        totals = {}
                        for k in hit:
                            lane = lanes.get(frozenset(t.model.geom_bodyid[pairs[k]]))
                            if lane:
                                mj.mj_contactForce(t.model, d, k, wrench)
                                totals[lane] = totals.get(lane, 0.0) + float(wrench[0])
                        for lane, force in totals.items():
                            if force > impacts.get(lane, (None, 0))[1]:
                                impacts[lane] = (len(history), force)
                                peak = True
            if not regular and not peak:
                return
            moment, pose = (d.time - t.dt, before) if lanes else (d.time, d.qpos.copy())
            history.append((moment, t.force, t.arm.tip(d).copy(), pose, impact))
            if len(frames) == 1 and t.force > 0.1:
                add("Contact", "detail")

        t._step = sample
        for action in actions:
            t.act(action)
            if t.error:
                break
        if not t.error:
            t._settle(0.25)
        add("Final", "top")
        add("Profile", "side")
        if inspection:
            add("Oblique", "detail")
        add("Overview", "arm")
        _contact_strip(t, history, file.with_name("contacts.png"), inspection, impacts)
        if inspection:
            _transfers(t, history, file.with_name("transfers.png"))
            _passages(t, history, file.with_name("passages.png"))
    out = Image.new("RGB", (len(frames) * 368, 398), (17, 28, 40))
    draw = ImageDraw.Draw(out)
    for i, (label, view) in enumerate(frames):
        out.paste(view, (368 * i, 30))
        draw.text((368 * i + 10, 7), label, fill="white", font_size=14)
    out.save(file)


def audit(
    slug,
    seed,
    level,
    folder=None,
    *,
    render=False,
    actions=None,
    interface="hybrid",
    blueprint=None,
    inspection=False,
    replay_completion=None,
):
    design = build(slug, seed, level, blueprint)
    if design.reference_skills is not None and interface == "hybrid":
        interface = "joints"
    if actions is None and interface == "servo":
        raise ValueError("Servo audit requires recorded actions")
    if actions is None:
        if interface == "joints":
            from .experiment import joint_library

            with closing(Trial(design)) as t:
                library = joint_library(t, privileged=True)
                actions = [v for name in design.reference for v in library[name]]
        else:
            actions = design.reference
    failures = []
    cases = []
    for dt in (0.002, 0.001):
        r = run(
            slug,
            seed,
            level,
            dt=dt,
            actions=actions,
            model="audit",
            rgb=False,
            interface=interface,
            blueprint=blueprint,
            replay_completion=replay_completion,
        )
        p = r["physics"]
        if not r["success"]:
            failures.append(f"{dt * 1000:g}ms: {r['reason']}")
        if p["warnings"] or p["external"] or not p["contact_ms"]:
            failures.append("No physical contact or invalid dynamics")
        if p["final_hand_force_n"] > 0.05:
            failures.append("Unreleased object")
        if p["peak_speed_ratio"] > 1.0 or p["penetration_mm"] > 2.0:
            failures.append("Velocity or contact tolerance exceeded")
        if (
            r["success"]
            and "support_loads" in r
            and r["support_loads"]["max_relative_residual"] > 0.01
        ):
            failures.append("Vertical load residual above one percent after release")
        cases.append(
            dict(
                step_ms=dt * 1000,
                completion=r["completion"],
                final_tip_mm=r["final"]["tip_mm"],
                support_loads=r.get("support_loads"),
                normal_impulse_ns=r["normal_impulse_ns"],
                integration_ms=dt * 1000 / getattr(design, "substeps", 1),
                reason=r["reason"],
                final=r["final"]["measurements"],
                **p,
            )
        )
    with closing(Trial(design)) as idle:
        idle._settle(1.0)
        if idle.error or idle.success() or idle.contacts:
            failures.append("Invalid idle control")
    report = {
        "task": slug,
        "substeps": getattr(design, "substeps", 1),
        "level": level,
        "seed": seed,
        "scene": r["scene"],
        "passed": not failures,
        "failures": failures,
        "runs": cases,
        "idle": telemetry(idle),
    }
    if folder:
        folder = Path(folder)
        dump(folder / "audit.json", report)
        if render:
            sheet(
                design, actions, folder / "review.png", interface=interface, inspection=inspection
            )
    return report
