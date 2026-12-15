"""Replay recorded actions in fresh MuJoCo simulations without loading the policy."""

import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from blind_keys.control import AUDIO_HZ

from .protocol import BLIND, TASK, apply, finish, make_trial
from .report import read_record, read_run, summarize
from .robots import CONDITION_FIELDS, canonical, episode_identity

_FPS = 25


class _KeyAudio:
    """Align the agent's recorded waveform with the first visible contact of each stroke."""

    def __init__(self):
        self.pcm = bytearray()
        self.onset = None

    def frame(self, trial):
        if self.onset is None and trial.data.ncon:
            self.onset = len(self.pcm)
        # One frame of mono float32 silence, including the initial and final stills.
        self.pcm.extend(bytes(4 * AUDIO_HZ // _FPS))

    def after_step(self, trial):
        start, self.onset = self.onset, None
        # Interrupted strokes leave the previous reading latched.
        if start is not None and trial.reason in ("", "success", "wrong_key", "action_budget"):
            samples = np.asarray(trial.readings()["audio"], dtype="<f4").tobytes()
            self.pcm[start : start + len(samples)] = samples

    def mux(self, ffmpeg, silent, path):
        command = [ffmpeg, "-loglevel", "error", "-nostdin", "-n", "-i", str(silent.absolute())]
        command += ["-f", "f32le", "-ar", str(AUDIO_HZ), "-ac", "1", "-i", "pipe:0"]
        command += ["-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-b:a", "96k"]
        command += ["-movflags", "+faststart", str(path.absolute())]
        result = subprocess.run(command, input=self.pcm, stderr=subprocess.PIPE, check=False)
        if result.returncode:
            raise RuntimeError(f"Audio mux failed: {result.stderr.decode(errors='replace')}")


@contextmanager
def _record(path, robot, task, sound=None):
    if path is None:
        yield None
        return
    if path.exists():
        raise ValueError(f"Video already exists at {path}")
    if path.suffix.lower() != ".mp4":
        raise ValueError("Use an MP4 video filename")
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("Install the video extra with pip install '.[video]'") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    size = (1056, 352 if robot == "carriage" else 704) if task == TASK else (1280, 640)
    with TemporaryDirectory(dir=path.parent) if sound else nullcontext() as tmp:
        target = Path(tmp) / "silent.mp4" if tmp else path
        stream = imageio_ffmpeg.write_frames(
            str(target),
            size,
            fps=_FPS,
            codec="libx264",
            quality=8,
            output_params=["-movflags", "+faststart"],
        )
        stream.send(None)

        def frame(trial):
            if sound:
                sound.frame(trial)
            stream.send(trial.video_frame())

        try:
            yield frame
        finally:
            stream.close()
        if sound:
            sound.mux(imageio_ffmpeg.get_ffmpeg_exe(), target, path)


def replay(folder, case_id=None, video=None):
    folder = Path(folder)
    manifest, rows, suite = read_run(folder)
    task, track = manifest["task"], manifest["track"]
    identity = episode_identity(manifest)
    robot = identity["robot"]
    sensors = identity.get("sensors", "none")
    if video and case_id is None:
        case_id = suite[0].id
    if case_id is not None and case_id not in manifest["case_ids"]:
        raise ValueError("Unknown case. See run.json for the case IDs")
    verified = []
    for case, row in zip(suite, rows, strict=True):
        if case_id is not None and case.id != case_id:
            continue
        sound = _KeyAudio() if video and task == BLIND and sensors in ("audio", "both") else None
        with _record(video, robot, task, sound) as frame:
            trial = make_trial(
                track,
                case.layout,
                frame,
                task=task,
                robot=robot,
                arm=manifest.get("arm"),
                occlusion=identity["occlusion"],
                sensors=sensors,
            )
            try:
                if frame:
                    frame(trial)
                for action in row["actions"]:
                    if trial.done:
                        raise ValueError(f"Extra actions after termination of {case.id}")
                    apply(trial, track, action, task=task)
                    if sound:
                        sound.after_step(trial)
                if frame:
                    frame(trial)
                # Rejected model outputs have no physical action to replay.
                if not trial.done and row["reason"] == "invalid_action":
                    trial.reason = "invalid_action"
                measured = finish(case, trial, track, row["actions"], task=task)
                if "robot" in manifest:
                    measured.update(identity)
                if measured["scene_sha256"] != row["scene_sha256"]:
                    raise ValueError(
                        f"Scene changed since recording {case.id}. "
                        f"Replay with the original benchmark revision (version {manifest['version']})."
                    )
                if canonical(measured) != canonical(row):
                    raise ValueError(f"Replay mismatch for {case.id}")
                verified.append(case.id)
            finally:
                trial.close()
    if case_id is None:
        previous = read_record((folder / "summary.json").read_text(encoding="utf-8"))
        if "robot" not in manifest and CONDITION_FIELDS.isdisjoint(previous):
            previous.update(identity)
        if canonical(summarize(manifest, rows)) != canonical(previous):
            raise ValueError("Saved summary differs from replay")
    return verified
