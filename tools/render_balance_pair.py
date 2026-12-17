"""Render a synchronized comparison of the two level 4 smoke experiments."""

import argparse
from contextlib import ExitStack, closing
from functools import cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from balance.control import BalanceTrial
from balance.layout import pair
from balance.predict import BalancePolicy
from PIL import Image, ImageDraw, ImageFont

from reasoning_bench.presets import PRESETS

BG = "#101c29"
TEXT = "#faf8f3"
SUB = "#b8c5d0"
ACCENTS = ("#68e0ce", "#ffbe72")


@cache
def font(size):
    return ImageFont.load_default(size=size)


def frame(title, reference, actions, views, *, solved=False):
    screen = Image.new("RGB", (1280, 800), BG)
    draw = ImageDraw.Draw(screen)
    draw.text((24, 18), "BALANCE   /   04", font=font(19), fill=SUB)
    draw.text((215, 15), title, font=font(24), fill=TEXT)
    draw.text((1255, 18), f"Reference   {reference} mm", font=font(19), fill=TEXT, anchor="ra")
    for i, (action, (image, angle)) in enumerate(zip(actions, views, strict=True)):
        x = i * 640
        label = "A" if i == 0 else "B"
        accent = ACCENTS[i]
        draw.rectangle((x, 59, x + 639, 62), fill=accent)
        draw.text((x + 24, 78), f"Rig {label}", fill=accent, font=font(23))
        draw.text((x + 115, 78), action, fill=TEXT, font=font(23))
        draw.text((x + 615, 78), f"{angle:+.2f}°", anchor="ra", fill=accent, font=font(23))
        screen.paste(Image.fromarray(image), (x, 116))
    draw.line((639, 63, 639, 755), fill=BG, width=2)
    caption = (
        "Both placements passed   /   600 ms stable after release"
        if solved
        else "Panda   /   Local predictor   /   Free swings at 0.2x speed   /   Handovers omitted"
    )
    draw.text((640, 767), caption, fill=SUB, font=font(18), anchor="ma")
    return np.asarray(screen)


def compare(output):
    if output.exists():
        raise ValueError(f"Choose a new file, {output} already exists")
    output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        writer = stack.enter_context(
            closing(
                imageio_ffmpeg.write_frames(
                    str(output),
                    (1280, 800),
                    fps=25,
                    codec="libx264",
                    quality=8,
                    output_params=["-movflags", "+faststart"],
                )
            )
        )
        writer.send(None)

        def hold(image, count):
            for _ in range(count):
                writer.send(image)

        trials = [
            stack.enter_context(closing(BalanceTrial(layout, arm=PRESETS["panda"])))
            for layout in pair(0, level=4)
        ]
        policies = [BalancePolicy(), BalancePolicy()]
        views = [(trial.image(), trial.angle) for trial in trials]
        hold(frame("Same cubes, different hidden ballast", 240, ["Initial view"] * 2, views), 50)
        step = 0
        while not all(t.done for t in trials):
            step += 1
            labels, cameras, operations = [], [], set()
            for policy, trial in zip(policies, trials, strict=True):
                command = policy.act(trial.readings())
                op, cube, mm = command.split()
                operations.add(op)
                labels.append(f"Cube {cube}    /    {mm} mm")
                images = []

                def capture(t, buffer=images):
                    if (
                        t.contact_tick is not None
                        and t.withdrawal is not None
                        and t.loaded is not None
                    ):
                        buffer.append((t.image(), t.angle))

                trial.on_frame = capture
                trial.step(command)
                images.append((trial.image(), trial.angle))
                cameras.append(images)
            if len(operations) != 1:
                raise ValueError("This comparison requires synchronized decisions")
            final = op == "place"
            title = "Final placement after the reference shifts" if final else f"Probe {step}"
            reference = trials[0].layout.final_reference_mm if final else 240
            # Impact and settling times vary. Hold the final measured frame
            # of the earlier finisher while the other beam settles.
            for i in range(max(map(len, cameras))):
                views = [images[min(i, len(images) - 1)] for images in cameras]
                hold(frame(title, reference, labels, views), 5)
            if final and any(t.reason != "success" for t in trials):
                raise ValueError("The controller did not solve this pair")
            hold(frame(title, reference, labels, views, solved=final), 70 if final else 32)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    compare(cli.parse_args().out)
