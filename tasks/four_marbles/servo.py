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
        refine_impacts=False,
        pattern=None,
    ):
        if camera not in (None, "skylight", "diffuse", "perspective"):
            raise ValueError("Choose the default overhead camera, skylight, diffuse or perspective")
        if renderer is not None and (renderer != "cycles" or camera != "perspective"):
            raise ValueError("Four Marbles Cycles requires --camera perspective")
        if type(union_deck) is not bool:
            raise ValueError("Expected a boolean union_deck")
        if type(refine_impacts) is not bool or (refine_impacts and not layout.guarded):
            raise ValueError("Impact refinement requires the Deflect layout")
        self.impact_window = None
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
        if refine_impacts:
            from reasoning_bench.impact_window import ImpactWindow

            self.impact_window = ImpactWindow(self)
            self.scene_hash = hashlib.sha256(
                f"deflect-impact-v1/{self.scene_hash}".encode()
            ).hexdigest()

    def _integrate(self):
        if self.impact_window is None:
            return super()._integrate()
        opt = self.model.opt
        if opt.timestep != 0.001:
            raise ValueError("Impact refinement needs the original 1 ms servo clock")
        if not self.impact_window.sample(self):
            return super()._integrate()
        # Keep the motor command constant. Each step still updates the deck
        # contacts and safety peaks. Only one 1 ms wrench bin advances.
        sample = self._wrench_sample()
        opt.timestep = 0.000125
        try:
            for _ in range(8):
                self._servo_step(sample)
        finally:
            opt.timestep = 0.001
        if sample is not None:
            sample /= 8

    def _metrics(self):
        result = super()._metrics()
        if self.impact_window is not None:
            result.update(
                impact_triggers=self.impact_window.triggers,
                refined_ms=self.impact_window.refined_ms,
            )
        return result

    def image(self):
        if self.camera in ("skylight", "diffuse"):
            return self._lens.image(self)
        return super().image()

    def video_frame(self):
        # All overhead lenses use the original 640 px square framing.
        return FourMarblesTrial.video_frame(self)
