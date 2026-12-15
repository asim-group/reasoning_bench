"""Metrics computed over complete pairs. Summaries can be rebuilt from the episode log."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from linked_mazes.suites import cases

from .protocol import BUDGETS, INSTRUCTIONS, PROMPT, PROTOCOL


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
    result.update(_metrics(rows))
    result["outcomes"] = dict(sorted(Counter(r["reason"] for r in rows).items()))
    result["mean_actions"] = round(mean(r["steps"] for r in rows), 3)
    result["mean_sim_seconds"] = round(mean(r["time_s"] for r in rows), 4)
    result["peak_force_n"] = max(r["peak_force_n"] for r in rows)
    result["families"] = {
        name: _metrics([r for r in rows if r["family"] == name])
        for name in sorted({r["family"] for r in rows})
    }
    if result["track"] == "discrete":
        result.update(
            blocked_actions=sum(r["blocked"] for r in rows),
            optimal_successes=sum(r["success"] and r["steps"] == r["optimal_steps"] for r in rows),
            efficiency=round(mean(r["efficiency"] for r in rows), 6),
            first_left_optimal=sum(r["first_left_optimal"] is True for r in rows),
            first_left_missing=sum(r["first_left"] is None for r in rows),
        )
    else:
        result["contact_steps"] = sum(r["contact_steps"] for r in rows)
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


def read_run(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (folder / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    track = manifest["track"]
    if (
        manifest["protocol"] != PROTOCOL
        or manifest["instructions"] != INSTRUCTIONS[track]
        or manifest["budget"] != BUDGETS[track]
        or manifest["canonical_prompt"] != (manifest["prompt"] == PROMPT)
        or manifest["prompt_sha256"] != hashlib.sha256(manifest["prompt"].encode()).hexdigest()
    ):
        raise ValueError("Incompatible protocol or changed prompt")
    if (manifest["split"] == "custom") != (manifest["seeds"] is not None):
        raise ValueError("Custom seeds require a custom run")
    suite = cases(manifest["split"], manifest["seeds"])
    if [case.id for case in suite] != manifest["case_ids"] or len(rows) != len(suite):
        raise ValueError("Incomplete run or mismatched suite")
    for case, row in zip(suite, rows, strict=True):
        if (
            row["id"] != case.id
            or row["family"] != case.family
            or row["seed"] != case.seed
            or row["variant"] != case.variant
            or row["success"] != (row["reason"] == "success")
            or row["steps"] != len(row["actions"])
            or row["steps"] > BUDGETS[track]
        ):
            raise ValueError(f"Inconsistent episode {case.id}")
    return manifest, rows, suite


def display(summary):
    access = "privileged maps" if summary["privileged"] else ("RGB" if summary["rgb"] else "no RGB")
    canonical = "standard prompt" if summary["canonical_prompt"] else "custom prompt"
    print(f"{summary['protocol']}  /  {summary['track']}  /  {summary['split']}")
    print(f"{summary['policy']}  /  {access}  /  {canonical}")
    print(
        f"Score {summary['score']:g}/100    Both solved {summary['pairs_solved']}/{summary['pairs']}"
        f"    Episodes solved {summary['successes']}/{summary['episodes']}"
    )
    if summary["track"] == "discrete":
        print(
            f"Optimal {summary['optimal_successes']}/{summary['episodes']}    "
            f"Efficiency {summary['efficiency']:.1%}    Blocked moves {summary['blocked_actions']}"
        )
    else:
        print(
            f"Contact steps {summary['contact_steps']}    Peak normal force {summary['peak_force_n']} N"
        )
    print("Outcomes  " + ", ".join(f"{n} {reason}" for reason, n in summary["outcomes"].items()))
