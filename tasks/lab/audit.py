"""Cross-step replay and fixed-view, visually inspectable physics evidence."""

import io
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw

from .catalog import build
from .core import Trial
from .experiment import dump, picture, run, telemetry


def sheet(design, actions, file, *, interface="hybrid", inspection=False):
    """Match the first contact frame to physics time rather than a guessed keyframe."""
    frames = []
    with closing(Trial(design)) as t:

        def add(label, camera):
            view = picture(t, camera, 368)
            frames.append((f"{label}    {t.data.time:.2f} s", Image.open(io.BytesIO(view))))

        if interface == "joints":
            t.budget *= max(map(len, design.skills.values()))
        add("Initial", "top")

        def snap(trial):
            if len(frames) == 1 and trial.contacts:
                add("Contact", "detail")

        t.on_frame = snap
        for action in actions:
            t.act(action)
            if t.error:
                break
        t.on_frame = None
        if not t.error:
            t._settle(0.25)
        add("Final", "top")
        add("Profile", "side")
        if inspection:
            add("Oblique", "detail")
        add("Overview", "arm")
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
):
    design = build(slug, seed, level, blueprint)
    if actions is None:
        if interface == "joints":
            from .experiment import joint_library

            with closing(Trial(design)) as t:
                library = joint_library(t)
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
        cases.append(
            dict(step_ms=dt * 1000, reason=r["reason"], final=r["final"]["measurements"], **p)
        )
    with closing(Trial(design)) as idle:
        idle._settle(1.0)
        if idle.error or idle.success() or idle.contacts:
            failures.append("Invalid idle control")
    report = {
        "task": slug,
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
