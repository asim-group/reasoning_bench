"""Replay recorded actions in fresh MuJoCo simulations without loading the policy."""

from contextlib import contextmanager
from pathlib import Path

from .protocol import BALANCE, TASK, apply, finish, make_trial
from .report import read_record, read_run, summarize
from .robots import CONDITION_FIELDS, canonical, episode_identity

_FPS = 25


@contextmanager
def _record(path, robot, task):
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
    stream = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=_FPS,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    stream.send(None)

    def frame(trial):
        stream.send(trial.video_frame())

    try:
        yield frame
    finally:
        stream.close()


def replay(folder, case_id=None, video=None):
    folder = Path(folder)
    manifest, rows, suite = read_run(folder)
    task, track = manifest["task"], manifest["track"]
    identity = episode_identity(manifest)
    robot = identity["robot"]
    if video and case_id is None:
        case_id = suite[0].id
    if case_id is not None and case_id not in manifest["case_ids"]:
        raise ValueError("Unknown case. See run.json for the case IDs")
    verified = []
    for case, row in zip(suite, rows, strict=True):
        if case_id is not None and case.id != case_id:
            continue
        with _record(video, robot, task) as frame:
            trial = make_trial(
                track,
                case.layout,
                frame,
                task=task,
                robot=robot,
                arm=manifest.get("arm"),
                palm_profile=identity.get("palm_profile"),
                occlusion=identity["occlusion"],
                camera_only=identity.get("camera_only", False),
                lighting=identity.get("lighting"),
                camera=identity.get("camera"),
                renderer=identity.get("renderer"),
                support=identity.get("support"),
                wrist_sensors=identity.get("wrist_sensors", False),
                union_deck=identity.get("union_deck", False),
                refine_impacts=identity.get("refine_impacts", False),
                ball=case.paired_ball if identity.get("ball") == "paired" else identity.get("ball"),
            )
            try:
                if frame:
                    frame(trial)
                for action in row["actions"]:
                    if trial.done:
                        raise ValueError(f"Extra actions after termination of {case.id}")
                    apply(trial, track, action, task=task)
                if frame:
                    frame(trial)
                # Rejected model outputs have no physical action to replay.
                if not trial.done and row["reason"] == "invalid_action":
                    trial.reason = "invalid_action"
                measured = finish(case, trial, track, row["actions"], task=task)
                if task == BALANCE and "peak_mat_normal_n" not in row:
                    # Original v5 episodes stored one point during measurement only.
                    measured.pop("peak_mat_normal_n")
                    measured.pop("peak_mat_20ms_n")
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
