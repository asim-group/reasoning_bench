"""Replay recorded actions in fresh MuJoCo simulations without loading the policy."""

import json
from contextlib import contextmanager

from .protocol import apply, finish, make_trial
from .report import read_run, summarize


@contextmanager
def _record(path):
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
    stream = imageio_ffmpeg.write_frames(
        str(path),
        (1056, 352),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    stream.send(None)
    try:
        yield lambda trial: stream.send(trial.image())
    finally:
        stream.close()


def replay(folder, case_id=None, video=None):
    manifest, rows, suite = read_run(folder)
    track = manifest["track"]
    if video and case_id is None:
        case_id = suite[0].id
    if case_id is not None and case_id not in manifest["case_ids"]:
        raise ValueError("Unknown case. See run.json for the case IDs")
    verified = []
    for case, row in zip(suite, rows, strict=True):
        if case_id is not None and case.id != case_id:
            continue
        with _record(video) as frame:
            trial = make_trial(track, case.layout, frame)
            try:
                if frame:
                    frame(trial)
                for action in row["actions"]:
                    if trial.done:
                        raise ValueError(f"Extra actions after termination of {case.id}")
                    apply(trial, track, action)
                if frame:
                    frame(trial)
                # Rejected model outputs have no physical action to replay.
                if not trial.done and row["reason"] == "invalid_action":
                    trial.reason = "invalid_action"
                measured = finish(case, trial, track, row["actions"])
                if measured != row:
                    raise ValueError(f"Replay mismatch for {case.id}")
                verified.append(case.id)
            finally:
                trial.close()
    if case_id is None:
        previous = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if summarize(manifest, rows) != previous:
            raise ValueError("Saved summary differs from replay")
    return verified
