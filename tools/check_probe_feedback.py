"""Randomize the two camera views after a fixed public probe on a Blind Brake pair."""

import argparse
import json
import math
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from pathlib import Path
from random import Random

from lab import agents
from lab.cameras import cycles
from lab.catalog import build
from lab.core import Trial
from lab.experiment import (
    completion_prompt,
    decision_request,
    dump,
    joint_library,
    run,
    sense,
    validate_reply,
)

VIEWS = ("top", "side")
PROTOCOL = "blind-brake-camera-v2"


def digest(value):
    return sha256(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def prepare(pair, *, render):
    """Keep simulated worlds private and confirm their serialized requests match."""
    if pair not in (8, 10, 12, 14):
        raise ValueError("Choose the even seed of a transfer pair")
    frames = {}
    with ExitStack() as stack:
        for offset in range(2):
            design = build("blind-brake", pair + offset, 3)
            design.prompt = completion_prompt(design.prompt, "withdraw-80mm")
            t = stack.enter_context(closing(Trial(design)))
            t.budget *= max(map(len, design.skills.values()))
            if render:
                initial = cycles(t, VIEWS)
                if offset and frames["frozen"] != initial:
                    raise ValueError("Reset cameras expose the hidden condition")
                frames["frozen"] = initial
            history = []
            probe = joint_library(t)["probe"]
            for action in probe:
                t.act(action)
                history.append({"action": action, "after": sense(t)})
            if t.error or t.success() or t.budget - t.used != 6:
                raise ValueError("Invalid probe")
            request = decision_request(t, history, "joints", None, camera_only=True)
            if offset == 0:
                common = request
            elif digest(request) != digest(common):
                raise ValueError("A nonvisual policy input differs between the twins")
            if render:
                frames[str(pair + offset)] = cycles(t, VIEWS)
        if render and frames[str(pair)] == frames[str(pair + 1)]:
            raise ValueError("Probe produced no visual contrast")
        yield t, common, probe, frames


def order(pair, repeats, seed, protocol=PROTOCOL):
    rng = Random(seed)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Use a positive number of blocks")
    choices = [str(pair), str(pair + 1), "frozen"]
    if protocol == "blind-brake-camera-v1":
        return [view for _ in range(repeats) for view in rng.sample(choices, 3)]
    if protocol != PROTOCOL:
        raise ValueError("Unexpected protocol")
    # Counterbalance positions within every three blocks, including the stale view.
    labels = []
    while len(labels) < repeats * 3:
        group = rng.sample(choices, 3)
        for offset in rng.sample(range(3), 3):
            labels.extend(group[offset:] + group[:offset])
    return labels[: 3 * repeats]


def collect(folder, pair, repeats, model, seed):
    orderings = order(pair, repeats, seed)
    folder.mkdir(parents=True, exist_ok=False)
    with prepare(pair, render=True) as (_, request, probe, frames):
        manifest = {
            "protocol": PROTOCOL,
            "pair": pair,
            "repeats": repeats,
            "model": model,
            "order_seed": seed,
            "order": orderings,
            "request_sha256": digest(request),
            "probe": probe,
            "images": {},
        }
        for label, images in frames.items():
            manifest["images"][label] = [sha256(v).hexdigest() for v in images]
            for name, img in zip(VIEWS, images, strict=True):
                (folder / f"{label}-{name}.png").write_bytes(img)
        dump(folder / "experiment.json", manifest)
        for index, label in enumerate(orderings):
            answer, actual = agents.ask(model, *request, frames[label])
            dump(
                folder / f"decision-{index:03d}.json",
                {
                    "source": label,
                    "model": actual,
                    "request_sha256": digest(request),
                    "image_sha256": manifest["images"][label],
                    "answer": answer,
                },
            )
            print(f"Saved decision {index + 1}/{len(orderings)}", flush=True)


def score(folder):
    """Recompute every response on both worlds at both integration steps, offline."""
    m = json.loads((folder / "experiment.json").read_text())
    pair = m["pair"]
    labels = order(pair, m["repeats"], m["order_seed"], m["protocol"])
    if labels != m["order"]:
        raise ValueError("Unexpected protocol or trial order")
    seen = set()
    for label in set(labels):
        hashes = [
            sha256((folder / f"{label}-{view}.png").read_bytes()).hexdigest() for view in VIEWS
        ]
        if hashes != m["images"][label]:
            raise ValueError("Camera evidence changed")
        if tuple(hashes) in seen:
            raise ValueError("Repeated camera condition")
        seen.add(tuple(hashes))
    results = []
    with prepare(pair, render=False) as (trial, request, probe, _):
        if digest(request) != m["request_sha256"] or m["probe"] != probe:
            raise ValueError("Public prompt, observation or probe changed")
        for i, label in enumerate(labels):
            event = json.loads((folder / f"decision-{i:03d}.json").read_text())
            if (
                label != event["source"]
                or (
                    m["model"].startswith("codex/")
                    and event["model"] != m["model"].split("/", 1)[1]
                )
                or event["request_sha256"] != digest(request)
                or event["image_sha256"] != m["images"][label]
            ):
                raise ValueError("Decision evidence mismatch")
            actions = validate_reply(trial, "joints", event["answer"])
            item = {
                "source": label,
                "accepted": actions is not None,
                "actions": len(actions or []),
                "runs": [],
            }
            for seed in (pair, pair + 1):
                for dt in (0.002, 0.001):
                    r = run(
                        "blind-brake",
                        seed,
                        3,
                        interface="joints",
                        model="replay",
                        rgb=False,
                        actions=probe + (actions or []),
                        dt=dt,
                    )
                    p = r["physics"]
                    valid = not (
                        p["warnings"]
                        or p["external"]
                        or p["peak_speed_ratio"] > 1
                        or p["penetration_mm"] > 2
                        or r["reason"] == "invalid_physics"
                    )
                    item["runs"].append(
                        {
                            "seed": seed,
                            "integration_ms": r["integration_ms"],
                            "valid": valid,
                            "success": r["success"] and valid,
                            "outcome": r["reason"],
                            "xy_mm": r["final"]["measurements"]["front_blue_mm"],
                        }
                    )
            results.append(item)
    totals = {key: {"success": 0, "trials": 0} for key in ("matched", "swapped", "frozen")}
    for item in results:
        for seed in (pair, pair + 1):
            condition = (
                "frozen"
                if item["source"] == "frozen"
                else "matched"
                if item["source"] == str(seed)
                else "swapped"
            )
            totals[condition]["success"] += int(
                all(r["success"] for r in item["runs"] if r["seed"] == seed)
            )
            totals[condition]["trials"] += 1
    return {"both_steps": totals, "decisions": results}


def contrasts(result, pair):
    """Compare within-block outcomes. Each source generates one independent draw."""
    worlds = (pair, pair + 1)
    target = build("blind-brake", pair, 3)
    fine_ms = 1.0 / target.substeps
    with closing(Trial(target)) as t:
        goal = t.initial["target_mm"]
    choices = {
        "matched": (str(pair), str(pair + 1)),
        "swapped": (str(pair + 1), str(pair)),
        "frozen": ("frozen", "frozen"),
        **{f"fixed_{i}": (str(i), str(i)) for i in worlds},
    }
    decisions = result["decisions"]
    summary = {}
    for key, sources in choices.items():
        blocks = []
        errors = []
        for start in range(0, len(decisions), 3):
            items = {item["source"]: item for item in decisions[start : start + 3]}
            wins = []
            for world, source in zip(worlds, sources, strict=True):
                samples = [r for r in items[source]["runs"] if r["seed"] == world]
                if {row["integration_ms"] for row in samples} != {fine_ms, 2 * fine_ms}:
                    raise ValueError("Missing physical replay")
                wins.append(all(r["success"] for r in samples))
                fine = next(r for r in samples if r["integration_ms"] == fine_ms)
                if fine["valid"]:
                    errors.append(math.dist(fine["xy_mm"], goal))
            blocks.append(sum(wins))
        summary[key] = {
            "wins_per_block": blocks,
            "both_won": blocks.count(2),
            "mean_fine_error_mm": round(sum(errors) / len(errors), 3)
            if len(errors) == len(blocks) * 2
            else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", type=int, choices=(8, 10, 12, 14), default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--order-seed", type=int, default=17)
    parser.add_argument("--model", default=agents.ASTRA)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute from saved decisions without invoking a model",
    )
    args = parser.parse_args()
    if not args.verify:
        collect(args.out, args.pair, args.repeats, args.model, args.order_seed)
    result = score(args.out)
    target = args.out / "results.json"
    if not args.verify:
        dump(target, result)
    elif result != json.loads(target.read_text()):
        raise ValueError("Physical replay differs from saved results")
    print(json.dumps(result["both_steps"]))
    pair = json.loads((args.out / "experiment.json").read_text())["pair"]
    print(json.dumps(contrasts(result, pair), indent=2))


if __name__ == "__main__":
    main()
