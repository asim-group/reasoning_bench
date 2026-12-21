"""Metrics computed over complete pairs. Summaries can be rebuilt from the episode log."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from balance import layout as balance
from four_marbles import layout as four_marbles
from linked_mazes.layout import MOVES

from . import __version__
from .protocol import (
    BALANCE,
    FOUR_MARBLES,
    FOUR_SERVO,
    TASK,
    TASKS,
    TRAY_TASKS,
    action_budget,
    default_prompt,
    policy_instructions,
    task_cases,
)
from .robots import CONDITION_FIELDS, access, canonical, episode_identity, validate_robot

_FIELDS = {
    "version",
    "protocol",
    "task",
    "track",
    "budget",
    "split",
    "seeds",
    "case_ids",
    "policy",
    "builtin",
    "privileged",
    "rgb",
    "prompt",
    "prompt_sha256",
    "canonical_prompt",
    "instructions",
    "versions",
}


def _metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"]].append(row)
    if not groups or any(
        sorted(r["variant"] for r in pair) != ["A", "B"] for pair in groups.values()
    ):
        raise ValueError("Each seed requires one A and one B")
    passed = sum(all(r["success"] for r in pair) for pair in groups.values())
    return {
        "episodes": len(rows),
        "successes": sum(r["success"] for r in rows),
        "pairs": len(groups),
        "pairs_solved": passed,
        "score": round(100 * passed / len(groups), 4),
    }


def summarize(manifest, rows):
    if [r["id"] for r in rows] != manifest["case_ids"]:
        raise ValueError("Incomplete run or mismatched case order")
    result = {
        k: manifest[k]
        for k in (
            "protocol",
            "track",
            "split",
            "policy",
            "privileged",
            "rgb",
            "canonical_prompt",
            "prompt_sha256",
        )
    }
    result.update(episode_identity(manifest))
    if "robot" in manifest:
        result["task"] = manifest["task"]
    result.update(_metrics(rows))
    result["outcomes"] = dict(sorted(Counter(r["reason"] for r in rows).items()))
    result["mean_actions"] = round(mean(r["steps"] for r in rows), 3)
    if manifest.get("start_at_gate"):
        from marble_maze.gate_start import counts

        prefix = counts(union_deck=manifest.get("union_deck", False))
        result["mean_policy_actions"] = round(mean(r["steps"] - prefix[r["seed"]] for r in rows), 3)
    result["mean_sim_seconds"] = round(mean(r["time_s"] for r in rows), 4)
    if manifest.get("refine_impacts"):
        result["refined_ms"] = sum(row["refined_ms"] for row in rows)
        result["impact_triggers"] = sum(row["impact_triggers"] for row in rows)
    result["peak_force_n"] = max(r["peak_force_n"] for r in rows)
    result["families"] = {
        name: _metrics([r for r in rows if r["family"] == name])
        for name in sorted({r["family"] for r in rows})
    }
    if manifest["task"] == BALANCE:
        if "peak_mat_normal_n" in rows[0]:
            for name in ("peak_mat_normal_n", "peak_mat_20ms_n"):
                result[name] = max(row[name] for row in rows)
        result["mean_probes"] = round(mean(r["probes"] for r in rows), 3)
        result["mean_abs_final_angle_deg"] = round(mean(abs(r["final_angle_deg"]) for r in rows), 4)
    elif result["track"] == "discrete":
        result.update(
            blocked_actions=sum(r["blocked"] for r in rows),
            optimal_successes=sum(r["success"] and r["steps"] == r["optimal_steps"] for r in rows),
            efficiency=round(mean(r["efficiency"] for r in rows), 6),
            first_left_optimal=sum(r["first_left_optimal"] is True for r in rows),
            first_left_missing=sum(r["first_left"] is None for r in rows),
        )
    else:
        result["contact_steps"] = sum(r["contact_steps"] for r in rows)
        if manifest["task"] == FOUR_MARBLES:
            result["mean_seated"] = round(mean(r["seated"] for r in rows), 3)
            result["mean_best_seated"] = round(mean(r["best_seated"] for r in rows), 3)
    return result


def write_report(folder, summary, rows):
    fields = [
        k for k in rows[0] if k not in ("actions", "moves") and not isinstance(rows[0][k], list)
    ]
    with (folder / "episodes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON fields in saved run")
    return fields


def read_record(text):
    record = json.loads(text, object_pairs_hook=_unique_fields)
    if not isinstance(record, dict):
        raise TypeError("Expected a JSON object in saved run")
    canonical(record)  # Reject non-finite numbers, including overflowing JSON exponents.
    return record


def _valid_measurements(row, task, track):
    """Reject malformed inputs to summary metrics. Replay checks the underlying physics."""
    for key in ("peak_force_n", "time_s"):
        if type(row[key]) not in (int, float) or row[key] < 0:
            return False
    actions = row["actions"]
    if row.get("refine_impacts"):
        from .impact_window import WINDOW_MS

        duration = round(row["time_s"] * 1000)
        if not (
            type(row.get("impact_triggers")) is int
            and type(row.get("refined_ms")) is int
            and 0 <= row["impact_triggers"] <= row["refined_ms"] <= duration
            and row["refined_ms"] <= WINDOW_MS * row["impact_triggers"]
        ):
            return False
    elif "refined_ms" in row or "impact_triggers" in row:
        return False
    if task == BALANCE:
        if "peak_mat_normal_n" in row or "peak_mat_20ms_n" in row:
            peak, mean20 = row.get("peak_mat_normal_n"), row.get("peak_mat_20ms_n")
            if not (
                type(peak) in (int, float)
                and type(mean20) in (int, float)
                and peak >= row["peak_force_n"]
                and 0 <= mean20 <= peak
            ):
                return False
        return (
            all(balance.valid_action(a) for a in actions)
            and (row["level"] != 1 or all(int(a.split()[2]) in balance.MARKS for a in actions))
            and all(a.startswith("probe ") for a in actions[:-1])
            and (not row["success"] or bool(actions and actions[-1].startswith("place ")))
            and type(row["probes"]) is int
            and row["probes"] == sum(a.startswith("probe ") for a in actions)
            and type(row["dwell_ms"]) is int
            and 0 <= row["dwell_ms"] <= balance.HOLD_MS
            and type(row["final_angle_deg"]) in (int, float)
            and (
                not row["success"]
                or (
                    row["dwell_ms"] == balance.HOLD_MS
                    and abs(row["final_angle_deg"]) <= balance.ANGLE_DEG
                )
            )
        )
    if task == FOUR_MARBLES and not (
        type(row["seated"]) is int
        and type(row["best_seated"]) is int
        and 0 <= row["seated"] <= row["best_seated"] <= 4
        and type(row["dwell_ms"]) is int
        and 0 <= row["dwell_ms"] <= four_marbles.DWELL_MS
        and (row["dwell_ms"] == 0 or row["seated"] == 4)
        and (
            not row["success"]
            or (
                row["dwell_ms"] == four_marbles.DWELL_MS
                and row["grasped"] is True
                and row["lifted"] is True
            )
        )
    ):
        return False
    if task in TRAY_TASKS and track == "servo":
        from marble_maze.servo import valid_action

        return (
            type(row["contact_steps"]) is int
            and 0 <= row["contact_steps"] <= len(actions)
            and all(isinstance(a, list) and valid_action(a) for a in actions)
            and type(row["dwell_ms"]) is int
            and 0 <= row["dwell_ms"] <= 400
            and (
                not row["success"]
                or (row["dwell_ms"] == 400 and row["grasped"] is True and row["lifted"] is True)
            )
            and all(
                type(row.get(k)) in (int, float) and row[k] >= 0
                for k in (
                    "peak_handle_force_n",
                    "peak_handle_moment_nm",
                    "peak_effort_nm",
                    "peak_joint_speed_rad_s",
                    "peak_pad_error_mm",
                )
            )
        )
    if track == "continuous":
        width = 5 if task in TRAY_TASKS else 3
        return (
            type(row["contact_steps"]) is int
            and 0 <= row["contact_steps"] <= len(actions)
            and all(
                isinstance(a, list)
                and len(a) == width
                and all(type(v) in (int, float) and -1 <= v <= 1 for v in a)
                for a in actions
            )
        )
    blocked = row["blocked_at"]
    return (
        all(a in tuple(MOVES) for a in actions)
        and row["moves"] == "".join(actions)
        and isinstance(blocked, list)
        and all(type(n) is int and 1 <= n <= len(actions) for n in blocked)
        and blocked == sorted(set(blocked))
        and type(row["blocked"]) is int
        and row["blocked"] == len(blocked)
        and type(row["optimal_steps"]) is int
        and row["optimal_steps"] > 0
        and type(row["efficiency"]) in (int, float)
        and 0 <= row["efficiency"] <= 1
        and row["first_left"] in (None, "U", "D")
        and (row["first_left_optimal"] is None or type(row["first_left_optimal"]) is bool)
    )


def read_run(folder):
    folder = Path(folder)
    manifest = read_record((folder / "run.json").read_text(encoding="utf-8"))
    if (
        manifest.get("version")
        not in (
            "0.1.0",
            "0.2.0",
            "0.3.0",
            "0.4.0",
            "0.5.0",
            "0.6.0",
            "0.7.0",
            "0.8.0",
            "0.9.0",
            "0.9.1",
            __version__,
        )
        or set(manifest) - CONDITION_FIELDS != _FIELDS
    ):
        raise ValueError("Incomplete or unsupported run manifest")
    validate_robot(manifest)
    identity = canonical(episode_identity(manifest) if "robot" in manifest else {})
    rows = [
        read_record(line)
        for line in (folder / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    task, track = manifest["task"], manifest["track"]
    if task not in TASKS or ("robot" not in manifest and task != TASK):
        raise ValueError("Unsupported task for this run format")
    spec = TASKS[task]
    continuation = manifest.get("start_at_gate", False)
    protocol = FOUR_SERVO if task == FOUR_MARBLES and track == "servo" else spec.protocol
    if continuation:
        from marble_maze import gate_start

        protocol = gate_start.protocol(manifest.get("union_deck", False))
    if task == BALANCE and manifest["protocol"] == "balance-v3":
        raise ValueError("Balance v3 used a delayed loading brake. Replay with version 0.9.0.")
    if task == BALANCE and manifest["protocol"] == "balance-v4":
        raise ValueError("Balance v4 used an active loading brake. Replay with version 0.9.1.")
    if (
        manifest["protocol"] != protocol
        or track not in spec.budgets
        or manifest["instructions"]
        != policy_instructions(
            task,
            track,
            manifest.get("camera_only", False),
            manifest.get("camera"),
            start_at_gate=continuation,
        )
        or type(manifest["budget"]) is not int
        or manifest["budget"] != action_budget(task, track, manifest.get("level"))
        or not isinstance(manifest["prompt"], str)
        or not manifest["prompt"].strip()
        or manifest["canonical_prompt"]
        is not (
            manifest["prompt"]
            == default_prompt(task, manifest.get("maze", "classic"), start_at_gate=continuation)
        )
        or manifest["prompt_sha256"] != hashlib.sha256(manifest["prompt"].encode()).hexdigest()
        or not isinstance(manifest["policy"], str)
        or not manifest["policy"]
    ):
        raise ValueError("Incompatible protocol or changed prompt")
    builtin = manifest["builtin"]
    settings = access(
        task,
        track,
        builtin,
        rgb=manifest["rgb"],
        occlusion=manifest.get("occlusion", "none"),
        camera_only=manifest.get("camera_only", False),
        lighting=manifest.get("lighting"),
        camera=manifest.get("camera"),
        renderer=manifest.get("renderer"),
        support=manifest.get("support"),
        wrist_sensors=manifest.get("wrist_sensors", False),
        union_deck=manifest.get("union_deck", False),
        refine_impacts=manifest.get("refine_impacts", False),
        maze=manifest.get("maze", "classic"),
        start_at_gate=continuation,
        share_reset=manifest.get("share_reset", False),
        ball=manifest.get("ball"),
    )
    actual = {k: manifest.get(k, "none") for k in settings}
    if canonical(settings) != canonical(actual) or (builtin and manifest["policy"] != builtin):
        raise ValueError("Incompatible visibility or policy access")
    if (manifest["split"] == "custom") != (manifest["seeds"] is not None) or (
        manifest["seeds"] is not None and not isinstance(manifest["seeds"], list)
    ):
        raise ValueError("Custom seeds require a custom run")
    suite = task_cases(
        task,
        manifest["split"],
        manifest["seeds"],
        maze=manifest.get("maze", "classic"),
        level=manifest.get("level"),
        ball=manifest.get("ball"),
    )
    if [case.id for case in suite] != manifest["case_ids"] or len(rows) != len(suite):
        raise ValueError("Incomplete run or mismatched suite")
    for case, row in zip(suite, rows, strict=True):
        if task == BALANCE and ("peak_mat_normal_n" in row) != ("peak_mat_normal_n" in rows[0]):
            raise ValueError("Mixed Balance contact measurements")
        if (
            row["id"] != case.id
            or (task in TRAY_TASKS and row.get("construction") != case.paired_ball)
            or row["family"] != case.family
            or canonical({k: row[k] for k in CONDITION_FIELDS.intersection(row)}) != identity
            or type(row["seed"]) is not int
            or row["seed"] != case.seed
            or row["variant"] != case.variant
            or not isinstance(row["reason"], str)
            or not row["reason"]
            or not re.fullmatch("[a-f0-9]{64}", row["scene_sha256"])
            or row["success"] is not (row["reason"] == "success")
            or type(row["steps"]) is not int
            or not isinstance(row["actions"], list)
            or row["steps"] != len(row["actions"])
            or row["steps"] > manifest["budget"]
            or not _valid_measurements(row, task, track)
        ):
            raise ValueError(f"Inconsistent episode {case.id}")
        if continuation:
            prefix = gate_start.commands(
                case, row["scene_sha256"], union_deck=manifest.get("union_deck", False)
            )
            if canonical(row["actions"][: len(prefix)]) != canonical(prefix):
                raise ValueError(f"Changed gate approach for {case.id}")
        if task == BALANCE and row["success"]:
            cube = int(row["actions"][-1].split()[1])
            if case.layout.masses[cube] != max(case.layout.masses):
                raise ValueError(f"Incorrect cube in successful episode {case.id}")
    return manifest, rows, suite


def display(summary):
    visibility = "privileged" if summary["privileged"] else ("RGB" if summary["rgb"] else "no RGB")
    prompt = "standard prompt" if summary["canonical_prompt"] else "custom prompt"
    condition = f"  /  maze {summary['maze']}" if "maze" in summary else ""
    if "ball" in summary:
        condition += f"  /  ball {summary['ball']}"
    if summary.get("task") in TRAY_TASKS and summary.get("camera_only"):
        condition += "  /  camera-only"
        if "lighting" in summary:
            condition += f"  /  lighting {summary['lighting']}"
        if "camera" in summary:
            condition += f"  /  camera {summary['camera']}"
        if "renderer" in summary:
            condition += f"  /  {summary['renderer']}"
        if summary.get("share_reset"):
            condition += "  /  shared reset"
        if summary.get("start_at_gate"):
            condition += (
                f"  /  gate continuation ({summary['mean_policy_actions']:g} mean policy actions)"
            )
        if "support" in summary:
            condition += "  /  contact stand"
        if summary.get("wrist_sensors"):
            condition += "  /  wrist sensors"
        if summary.get("tray_estimate"):
            condition += "  /  tray estimate"
        if summary.get("servo_monitor"):
            condition += "  /  servo monitor"
        if summary.get("union_deck"):
            condition += "  /  union deck"
        if summary.get("refine_impacts"):
            condition += f"  /  refined impacts ({summary['refined_ms']} ms)"
    if "level" in summary:
        mode = "camera-only" if summary["camera_only"] else "numeric needle"
        condition = f"  /  level {summary['level']}  /  {mode}"
        if summary.get("palm_profile"):
            condition += f"  /  palm {summary['palm_profile']}"
        if summary.get("camera") == "scale":
            condition += "  /  scale without arm telemetry"
        if summary.get("renderer"):
            condition += f"  /  {summary['renderer']}"
        if summary.get("share_reset"):
            condition += "  /  shared reset"
    print(f"{summary['protocol']}  /  {summary['track']}  /  {summary['split']}{condition}")
    print(f"Robot {summary['robot']}  /  occlusion {summary['occlusion']}")
    print(f"Robot SHA-256 {summary['robot_sha256']}")
    print(f"{summary['policy']}  /  {visibility}  /  {prompt}")
    print(
        f"Score {summary['score']:g}/100    Both solved {summary['pairs_solved']}/{summary['pairs']}"
        f"    Episodes solved {summary['successes']}/{summary['episodes']}"
    )
    if summary.get("task") == BALANCE:
        if "peak_mat_normal_n" in summary:
            print(
                f"Peak cube load on mat {summary['peak_mat_normal_n']:.2f} N    "
                f"Peak 20 ms mean {summary['peak_mat_20ms_n']:.2f} N"
            )
        print(
            f"Mean probes {summary['mean_probes']:g}    "
            f"Mean absolute final angle {summary['mean_abs_final_angle_deg']:g} deg"
        )
    elif summary["track"] == "discrete":
        print(
            f"Optimal {summary['optimal_successes']}/{summary['episodes']}    "
            f"Efficiency {summary['efficiency']:.1%}    Blocked moves {summary['blocked_actions']}"
        )
    else:
        if summary.get("task") == FOUR_MARBLES:
            print(
                f"Mean seated at end {summary['mean_seated']:g}/4    "
                f"Mean best seated {summary['mean_best_seated']:g}/4"
            )
        print(
            f"Contact steps {summary['contact_steps']}    Peak normal force {summary['peak_force_n']} N"
        )
    print("Outcomes  " + ", ".join(f"{n} {reason}" for reason, n in summary["outcomes"].items()))
    if summary.get("task") == TASK and summary["outcomes"].get("contact_limit"):
        print(
            "Contact stops an episode above 20 N normal force or 0.5 mm penetration. "
            f"Peak force across this run was {summary['peak_force_n']:.2f} N."
        )
