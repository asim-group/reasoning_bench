"""Joint-level actuation of the four-pocket SO-101 fixture."""

import hashlib

from marble_maze.servo import ServoTrial

from .control import FourMarblesTrial
from .layout import BUDGET


class FourServoTrial(ServoTrial, FourMarblesTrial):
    """Run the joint safety checks before the four-ball dwell test at each millisecond."""

    def __init__(
        self,
        layout,
        *,
        arm,
        on_frame=None,
        step_limit=BUDGET,
        camera_only=True,
        camera=None,
        renderer=None,
        wrist_sensors=False,
        union_deck=False,
        pattern=None,
    ):
        if camera not in (None, "skylight", "diffuse", "perspective"):
            raise ValueError("Choose the default overhead camera, skylight, diffuse or perspective")
        if renderer is not None and (renderer != "cycles" or camera != "perspective"):
            raise ValueError("Four Marbles Cycles requires --camera perspective")
        if type(union_deck) is not bool:
            raise ValueError("Expected a boolean union_deck")
        # Use the four-ball scene, local positions and grade. ServoTrial supplies
        # direct actuation, grasp checks and motion limits for the shared rig.
        super().__init__(
            layout,
            arm=arm,
            on_frame=on_frame,
            step_limit=step_limit,
            camera_only=camera_only,
            camera="perspective" if camera == "perspective" else None,
            renderer=renderer,
            wrist_sensors=wrist_sensors,
        )
        self.staggered = layout.staggered
        self.guarded = layout.guarded
        self.shallow = layout.shallow_pair is not None
        if camera in ("skylight", "diffuse"):
            if camera == "diffuse":
                from . import diffuse as lens
            else:
                from . import optics as lens

            self.camera = camera
            self._lens = lens
            lens.configure(self)
        if union_deck or self.staggered:
            from .deck import MovingDeck

            self.union_deck = MovingDeck(self)
            self.scene_hash = hashlib.sha256(
                f"four-union-deck-v1/{self.scene_hash}".encode()
            ).hexdigest()
        if pattern is not None:
            from .inertia import configure

            configure(self, pattern)

    def image(self):
        if self.camera in ("skylight", "diffuse"):
            return self._lens.image(self)
        return super().image()

    def video_frame(self):
        # All overhead lenses use the original 640 px square framing.
        return FourMarblesTrial.video_frame(self)
