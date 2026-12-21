"""Reconstruct every camera-only tray decision without calling a model."""

import argparse
import base64
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from reasoning_bench.protocol import TRAY_TASKS
from reasoning_bench.report import read_run
from reasoning_bench.runner import run


def events(folder):
    rows = []
    for line in (folder / "decisions.jsonl").read_text().splitlines():
        row = json.loads(line)
        row.pop("latency_s", None)
        rows.append(row)
    return rows


def check(value, context):
    if not value:
        raise ValueError(f"Replay mismatch at {context}")


def check_measurements(value):
    if isinstance(value, dict):
        check(
            not set(value).intersection(
                {
                    "marble",
                    "marble_after",
                    "marbles",
                    "pockets",
                    "depths",
                    "shallow_pair",
                    "occupied",
                    "seated",
                    "best_seated",
                    "cell",
                    "nearest_cell",
                    "ball",
                    "paired_ball",
                    "construction",
                    "gate",
                    "gate_direction",
                    "gate_angle",
                    "vane_angle",
                }
            ),
            "object telemetry",
        )
        for child in value.values():
            check_measurements(child)
    elif isinstance(value, list):
        for child in value:
            check_measurements(child)


class Recorded:
    """Compare the regenerated request before supplying the recorded reply."""

    def __init__(self, path, config, rows):
        self.frames = path / "frames"
        self.config = config
        self.calls = [row for row in rows if row["status"] != "end"]
        self.cursor = 0
        self.images = Counter()
        self.digests = set()

    def verify_request(self, *, system, prompt, images, tools, timeout):
        check(self.cursor < len(self.calls), "extra request")
        row = self.calls[self.cursor]
        self.cursor += 1
        context = f"{row['episode']} call {row['call']}"
        state = json.loads(prompt)
        check_measurements(state)
        check(system == self.config["system"] and timeout == self.config["timeout_s"], context)
        check(state == row["request"] and tools == row["tools"], context)
        check(len(images) == len(row["image_sha256"]), f"{context} image count")
        if images:
            step = row["step"]
            times = [k * 50 for k in range(max(0, step - 2), step + 1)]
            check(state.get("image_times_ms") == times and len(images) == len(times), context)
        else:
            check("image_times_ms" not in state, context)
        for image, digest in zip(images, row["image_sha256"], strict=True):
            raw = base64.b64decode(image, validate=True)
            check(hashlib.sha256(raw).hexdigest() == digest, f"{context} rendered PNG")
            if self.frames.is_dir():
                check((self.frames / f"{digest}.png").read_bytes() == raw, f"{context} saved PNG")
            self.digests.add(digest)
        self.images[row["episode"]] += len(images)
        return row

    def decide(self, **request):
        row = self.verify_request(**request)
        return {
            "name": row["tool"],
            "arguments": row["arguments"],
            "usage": row["usage"],
            "model": row["model"],
        }


def audit(folder):
    folder = Path(folder)
    meta, episodes, _ = read_run(folder)
    check(meta["task"] in TRAY_TASKS and meta.get("camera_only"), "camera-only condition")
    config = json.loads((folder / "agent.json").read_bytes())
    check(
        config.get("servo_monitor", False) is meta.get("servo_monitor", False),
        "servo monitor setting",
    )
    check(
        config.get("tray_estimate", False) == meta.get("tray_estimate", False),
        "tray estimator setting",
    )
    original = events(folder)
    client = Recorded(folder, config, original)
    with (
        TemporaryDirectory() as tmp,
        patch("reasoning_bench.providers.resolve", return_value=client),
    ):
        result = run(
            out=tmp,
            policy="agent",
            model=config["model"],
            max_calls=config["max_calls_per_episode"],
            images=config["images"],
            timeout=config["timeout_s"],
            task=meta["task"],
            track=meta["track"],
            robot=meta["robot"],
            arm=meta.get("arm"),
            maze=meta.get("maze", "classic"),
            occlusion=meta["occlusion"],
            camera_only=True,
            lighting=meta.get("lighting"),
            camera=meta.get("camera"),
            renderer=meta.get("renderer"),
            start_at_gate=meta.get("start_at_gate", False),
            share_reset=meta.get("share_reset", False),
            support=meta.get("support"),
            wrist_sensors=meta.get("wrist_sensors", False),
            tray_estimate=config.get("tray_estimate", False),
            servo_monitor=config.get("servo_monitor", False),
            union_deck=meta.get("union_deck", False),
            refine_impacts=meta.get("refine_impacts", False),
            ball=meta.get("ball"),
            seeds=meta["seeds"],
            split=meta["split"],
            prompt=meta["prompt"],
            name=meta["policy"],
            progress=False,
        )
        check(client.cursor == len(client.calls), "missing request")
        check(events(Path(tmp)) == original, "decision trace")
        check(read_run(tmp)[1] == episodes, "action trace")
        check(result == json.loads((folder / "summary.json").read_bytes()), "summary")
    return {
        "scope": "Offline replay on a matching renderer. Compares requests, tools, PNG digests, actions and outcomes. Model identity is unauthenticated.",
        "decisions_sha256": hashlib.sha256((folder / "decisions.jsonl").read_bytes()).hexdigest(),
        "calls": client.cursor,
        "exposures": dict(client.images),
        "unique_pngs": len(client.digests),
        "checked_saved_pngs": client.frames.is_dir(),
        "outcomes": {r["id"]: r["reason"] for r in episodes},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = json.dumps(audit(args.folder), indent=2)
    if args.out:
        with args.out.open("x") as stream:
            stream.write(report + "\n")
    print(report)
