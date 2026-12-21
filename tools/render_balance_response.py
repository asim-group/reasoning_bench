"""Show the passive response to three Panda placements, aligned at mat contact."""

import argparse
from collections import deque
from contextlib import closing
from functools import cache
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from balance.control import BalanceTrial
from balance.layout import Layout
from PIL import Image, ImageDraw, ImageFont

from reasoning_bench.presets import PRESETS

FPS = 25
BEFORE = 38  # 1.52 s before loaded contact
AFTER = 138  # 5.52 s after loaded contact
WEIGHTS = (100, 200, 300)
COMMAND = "place 0 120"
PANEL = 480
SIZE = (3 * PANEL, 800)
BG, GRID, SUB, TEXT = "#101c29", "#344756", "#b8c5d0", "#faf8f3"
COLORS = ("#8acaff", "#68e0ce", "#ffbe72")


@cache
def font(size):
    return ImageFont.load_default(size=size)


def _record(grams):
    """Locate contact first, then render the same trajectory on exact frame boundaries."""
    layout = Layout(2, (grams / 1000, 0.120, 0.170))
    arm = PRESETS["panda"]
    with closing(BalanceTrial(layout, arm=arm)) as trial:
        trial.step(COMMAND)
        contact = trial.contact_tick
        if contact is None:
            raise RuntimeError(f"No loaded mat contact for {grams} g")
        stride = round(1 / (FPS * trial.model.opt.timestep))
        if not np.isclose(stride * trial.model.opt.timestep * FPS, 1):
            raise ValueError("Choose a frame rate that divides the physics rate")

    first, last = contact - BEFORE * stride, contact + AFTER * stride
    reactions = deque(maxlen=stride)
    frames = []

    class Recorder(BalanceTrial):
        def _tick(self):
            super()._tick()
            if self.data.qfrc_applied[self.axis] or self.data.qfrc_actuator[self.axis]:
                raise RuntimeError("Unexpected external torque at the beam pivot")
            if self.ticks <= first - stride:
                return
            reactions.append(self.stop_forces())
            if first <= self.ticks <= last and (self.ticks - first) % stride == 0:
                # The spectator sees the real arm as well as the instrument.
                renderer.update_scene(self.data, camera="top")
                view = Image.fromarray(renderer.render()).crop((0, 0, PANEL, 432))
                frames.append((view, self.displayed_angle, np.mean(reactions, axis=0)))

    with (
        closing(Recorder(layout, arm=arm)) as trial,
        mj.Renderer(trial.model, height=PANEL, width=PANEL) as renderer,
    ):
        trial.step(COMMAND)
        # Keep integrating the same MuJoCo data after the scoring window.
        while trial.ticks < last:
            trial._tick()
        if trial.contact_tick != contact or len(frames) != BEFORE + AFTER + 1:
            raise RuntimeError("Panda replay did not reproduce first contact")
        if any(warning.number for warning in trial.data.warning):
            raise RuntimeError("MuJoCo reported a warning")
    return frames


def _trace(draw, x, color, frames, i):
    """Beam angle on fixed axes. A vertical line marks the first load on the mat."""
    left, right = x + 64, x + PANEL - 26
    middle, height = 681, 42

    def point(index, angle):
        u = left + (right - left) * index / (BEFORE + AFTER)
        return round(u), round(middle - height * angle / 18)

    for angle, label in ((18, "+18°"), (0, "0°"), (-18, "-18°")):
        _, v = point(0, angle)
        draw.text((left - 10, v), label, font=font(15), fill=SUB, anchor="rm")
        draw.line((left, v, right, v), fill=GRID if angle else "#64788a")
    for sec in (0, 2, 4):
        u, _ = point(BEFORE + sec * FPS, 0)
        draw.line((u, middle - height, u, middle + height), fill=SUB if sec == 0 else GRID)
        draw.text((u, 741), f"{sec} s", font=font(15), fill=SUB, anchor="mm")
    trace = [point(k, frames[k][1]) for k in range(i + 1)]
    if i:
        draw.line(trace, fill=color, width=3, joint="curve")
    u, v = trace[-1]
    draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=color)


def _frame(runs, i, hold=False):
    screen = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(screen)
    draw.text((23, 12), "BALANCE   /   Same placement, three weights", font=font(26), fill=TEXT)
    draw.text(
        (23, 49),
        "Left reference    100 g at 240 mm      /      Right placement    120 mm",
        font=font(18),
        fill=SUB,
    )
    draw.text((1416, 12), f"{(i - BEFORE) / FPS:+.2f} s", font=font(29), fill=TEXT, anchor="ra")
    draw.text((1416, 49), "Time from first contact", font=font(18), fill=SUB, anchor="ra")
    for k, (grams, color, frames) in enumerate(zip(WEIGHTS, COLORS, runs, strict=True)):
        x = k * PANEL
        view, angle, (left, right) = frames[i]
        draw.rectangle((x, 82, x + PANEL - 1, 85), fill=color)
        draw.text((x + 23, 98), f"{grams} g", font=font(27), fill=color)
        draw.text((x + 456, 98), f"{angle:+.2f}°", font=font(26), anchor="ra", fill=TEXT)
        screen.paste(view, (x, 138))
        for dx, name, force in ((23, "Left stop", left), (258, "Right stop", right)):
            draw.text((x + dx, 583), name, font=font(18), fill=SUB)
            draw.text(
                (x + dx + 197, 581),
                f"{force:.2f} N",
                font=font(21),
                anchor="ra",
                fill=color if force >= 0.005 else SUB,
            )
        _trace(draw, x, color, frames, i)
        if k:
            draw.line((x, 82, x, 756), fill=BG, width=2)
    draw.line((22, 759, 1418, 759), fill=GRID)
    draw.text((23, 769), "MuJoCo   /   Panda   /   Physical demonstration", font=font(17), fill=SUB)
    mode = "Final frame" if hold else "1x speed"
    draw.text(
        (1416, 769),
        f"Positive angle means right side down     /     Stop forces averaged over 40 ms     /     {mode}",
        font=font(17),
        fill=SUB,
        anchor="ra",
    )
    return np.asarray(screen)


def render(output):
    if output.exists():
        raise ValueError(f"Choose a new file, {output} already exists")
    output.parent.mkdir(exist_ok=True, parents=True)
    runs = [_record(grams) for grams in WEIGHTS]
    with closing(
        imageio_ffmpeg.write_frames(
            str(output),
            SIZE,
            fps=FPS,
            codec="libx264",
            quality=8,
            output_params=["-movflags", "+faststart"],
        )
    ) as writer:
        writer.send(None)
        for i in range(BEFORE + AFTER + 1):
            writer.send(_frame(runs, i))
        still = _frame(runs, BEFORE + AFTER, hold=True)
        for _ in range(2 * FPS):
            writer.send(still)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    render(cli.parse_args().out)
