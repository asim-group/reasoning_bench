"""Film a level release on the standalone workshop balance under gravity."""

import argparse
from contextlib import closing
from math import degrees, isfinite
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from calibrate_workshop import ASSET, _loaded_model
from PIL import Image, ImageDraw, ImageFont


def render(path, left, right):
    if path.exists():
        raise ValueError(f"Choose a new file, {path} already exists")
    if min(left, right) < 0 or not all(map(isfinite, (left, right))):
        raise ValueError("Both load masses must be finite and nonnegative")
    model = _loaded_model(ASSET.read_bytes(), left, right)
    data = mj.MjData(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = ImageFont.load_default(size=24)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (1024, 640),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    with closing(writer), mj.Renderer(model, height=576, width=1024) as camera:
        for i in range(401):
            if i:
                mj.mj_step(model, data, nstep=round(0.04 / model.opt.timestep))
            mj.mj_forward(model, data)
            camera.update_scene(data, camera="bench")
            screen = Image.new("RGB", (1024, 640), "#101c29")
            screen.paste(Image.fromarray(camera.render()))
            draw = ImageDraw.Draw(screen)
            angle = degrees(data.joint("fulcrum").qpos[0])
            draw.text(
                (24, 594),
                f"Left  {left:g} g     /     Right  {right:g} g",
                fill="#faf8f3",
                font=label,
            )
            draw.text(
                (996, 594),
                f"MuJoCo     /     {data.time:.2f} s     /     {angle:+.3f}°",
                fill="#68e0ce",
                font=label,
                anchor="ra",
            )
            writer.send(np.asarray(screen))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--left-g", type=float, default=50)
    cli.add_argument("--right-g", type=float, default=51)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    render(args.out, args.left_g, args.right_g)
