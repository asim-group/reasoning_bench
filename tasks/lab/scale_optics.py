"""Use the optics, lighting and scale markings of the Balance perspective camera."""

import io

from balance.optics import BalanceCamera
from PIL import Image

from .cameras import camera_data
from .gimbal import MOUNTS

FOCUS = {"top": 0.99, "side": 0.656, "end": 0.49}


class ScaleLens(BalanceCamera):
    def __init__(self, t, view, samples):
        super().__init__(t, lens=True)
        self.view = view
        self.samples = samples

    def description(self, t):
        camera = t.data.camera(self.view)
        settings = super().description(t)
        if t.design.cameras["top"]["pos"] in MOUNTS:
            settings["satin_weights"] = True
        if self.view == "end":
            settings["end_view"] = True
        settings.update(
            top={
                "pos": camera.xpos.tolist(),
                "mat": camera.xmat.ravel().tolist(),
                "fovy": float(t.model.camera(self.view).fovy[0]),
            },
            focus_m=FOCUS[self.view],
            samples=self.samples,
        )
        return settings

    def snapshot(self, t):
        return self.transforms(camera_data(t))


def render(t, views, width, samples):
    if not views or any(v not in FOCUS or v not in t.design.cameras for v in views):
        raise ValueError("Unknown Scale Transfer camera")
    images = []
    for view in views:
        key = (view, samples)
        if key not in t.optics:
            t.optics[key] = ScaleLens(t, view, samples)
        im = Image.fromarray(t.optics[key].image())
        buf = io.BytesIO()
        im.resize((width, width), Image.Resampling.LANCZOS).save(buf, "PNG")
        images.append(buf.getvalue())
    return images
