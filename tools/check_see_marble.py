"""Run the visual Marble Maze baseline and a frozen-frame control.

From the repo root, use `python -m tools.check_see_marble --out results.jsonl`.
These diagnostic rows omit action traces. Use the normal benchmark CLI for
scored, replayable evaluations.
"""

import argparse
import json
from pathlib import Path

from examples.see_marble import Policy
from reasoning_bench.protocol import MARBLE, TASKS, task_cases
from reasoning_bench.robots import select_robot
from reasoning_bench.runner import episode


def trial(case, arm, cover, frozen):
    controller = Policy()
    reset_image = None

    def choose(obs):
        nonlocal reset_image
        if "marble" in obs:
            raise RuntimeError("Unexpected object telemetry")
        times = obs["frame_times_ms"]
        if len(times) != min(obs["step"] + 1, 3) or len(times) != len(obs["rgb_history"]) + 1:
            raise RuntimeError("Incomplete camera history")
        if reset_image is None:
            reset_image = obs["rgb"].copy()
        return controller.act(
            {
                "grasped": obs["grasped"],
                "proprio": obs["proprio"],
                "rgb": reset_image if frozen else obs["rgb"],
            }
        )

    result = episode(
        case,
        "continuous",
        TASKS[MARBLE].prompt,
        True,
        choose,
        task=MARBLE,
        robot="so101",
        arm=arm,
        occlusion=cover,
        camera_only=True,
    )
    keys = ("id", "success", "reason", "steps", "contact_steps", "goal_error_mm", "scene_sha256")
    return {
        "occlusion": cover,
        "rgb": "reset" if frozen else "live",
        **{key: result[key] for key in keys},
        "predicted_frames": controller.predicted_frames,
        "replans": controller.replans,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 364, 53])
    parser.add_argument("--occlusion", nargs="+", default=["none", "simple", "medium"])
    parser.add_argument("--freeze", action="store_true", help="Replace live RGB with reset RGB")
    args = parser.parse_args()
    _, arm = select_robot("so101", task=MARBLE)
    cases = task_cases(MARBLE, "smoke", tuple(args.seeds), maze="precision")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        for cover in args.occlusion:
            for case in cases:
                row = trial(case, arm, cover, args.freeze)
                print(json.dumps(row), file=stream, flush=True)
                print(cover, row["id"], row["reason"], row["steps"], flush=True)


if __name__ == "__main__":
    main()
