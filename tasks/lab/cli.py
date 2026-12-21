"""CLI adapter for the independent, single-episode Panda tasks."""

import json
import math
import re
import sys
from collections import Counter
from contextlib import closing, nullcontext
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from reasoning_bench import __version__
from reasoning_bench.policies import load_policy
from reasoning_bench.replay import _record
from reasoning_bench.report import read_record
from reasoning_bench.robots import canonical
from reasoning_bench.runner import _policy_label

from . import domino, palm
from .bayonet_load import condition as bayonet_condition
from .cameras import GUIDE_VIEWS
from .catalog import DOCK_TASKS, EXPERIMENTS, SERVO_TASKS, build
from .catalog import TASKS as CORE_TASKS
from .core import RATED
from .experiment import dump, run
from .flywheel import CROSSED
from .flywheel import condition as flywheel_condition
from .keeper import KEEPER_CAMERAS

PROTOCOL = "lab-v1"
TASKS = {**CORE_TASKS, **EXPERIMENTS}


def list_tasks(start):
    print("\nPanda manipulation lab   /   levels 1–3   /   one episode per seed")
    for number, (slug, (title, _)) in enumerate(CORE_TASKS.items(), start):
        print(f"Lab {number:02}   {slug}   {title}")
    for slug, (title, _) in EXPERIMENTS.items():
        print(f"Experimental   {slug}   {title}")


def _default_seeds(task):
    if task == "flywheel":
        return [24, 25]
    if task == "bayonet":
        return [32, 33]
    if task == "moving-catch":
        # Equal late positions at different speeds after the standard hold.
        return [100, 101]
    if task == "keyhole-track":
        # A matched order and two distinct positions on the same side.
        return [20, 21]
    if task == "inertial-trim":
        from .inertial_trim import LEVEL_TRANSPORT_START

        return [LEVEL_TRANSPORT_START, LEVEL_TRANSPORT_START + 1]
    return [0, 1] if task in EXPERIMENTS else [0]


def describe(task):
    title, ability = TASKS[task]
    first = _default_seeds(task)[0]
    print(f"{title}   /   {PROTOCOL}   /   Franka Panda, 7 joints and two driven fingers")
    print(f"\n{ability}. Example conditions for seed {first}")
    for level in range(1, 4):
        design = build(task, first, level)
        budget = (
            f"{design.budget * max(map(len, design.skills.values()), default=1)} joint commands"
            if task in EXPERIMENTS
            else f"{design.budget} strokes in hybrid mode"
        )
        print(f"\nLevel {level}   /   {budget}\n{design.prompt}")
    intro = (
        "Numeric commands only. "
        if task in EXPERIMENTS
        else "--interface hybrid accepts strokes and direct commands. "
    )
    scoring = (
        f"{title} scores both twins together. Use adjacent seeds {first} {first + 1}, "
        f"{first + 2} {first + 3} and so on. "
        "Incomplete pairs score zero."
        if task in EXPERIMENTS
        else "The Lab score is the percentage of individual episodes solved."
    )
    if task == "scale-transfer":
        print(
            "\nUse --interface servo --camera-only with a model or custom policy. "
            "Seeds 0–15 pair the same reference mark with two hidden cube masses. "
            "Level 3 withholds the reference mark from the text. "
            + scoring
            + " On seeds 16–47 solve both masses and both load offsets per mark for credit. "
            "Seeds 48–79 repeat the same cases with a pitch moment sensor. "
            "On 80–143 the beam also rolls. Solve both masses at four internal offsets per mark. "
            "Seeds 144–207 have a hidden offset along both axes. Repeat with the second camera "
            "mount on 208–271. Add 128 for fresh offsets on both mounts. "
            "From 144, hold through the last 600 ms of 6 seconds after landing. "
            "Add --palm-profile segmented-v1 to fit the palm collider to the visible housing. "
            "At level 3 keep pitch within 0.6 degrees and roll within 0.45 degrees. "
            "Solve all eight loads per group. Run distinct conditions separately."
        )
        return 0
    if task == "flywheel":
        print(
            "\nUse --interface servo --camera-only with a model or custom policy. "
            "The two images show the same scale from above and from the right. "
            "Seeds 0–11 cross six index angles with two hidden inertias. "
            "Seeds 12–23 pair changes in inertia and drag. The default 24–35 also enforce "
            "measured joint speed limits. "
            + scoring
            + " Run conditions separately. On 36–131 the score requires all four independent "
            "inertia and drag combinations for each index. Start with 36 37 38 39. "
            "Seeds 60–83 add a torque sensor offset. Seeds 84–107 and 108–131 repeat "
            "36–59 with lower and higher finger friction."
        )
        return 0
    if task == "bayonet":
        print(
            "\nUse --interface servo --camera-only with a model or custom policy. "
            "The top and side views show the direction of the retaining pockets. "
            "Finger impulses are available after every movement. Seeds 0–31 have a single "
            "pair of recesses. Seeds 32–63 change the target on matching hardware. "
            "On 64–87 identify the hidden spring and achieve the specified seating force. "
            "Seeds 88–95 limit impact. From 96, two hidden obstructions change pin clearance. "
            "Seeds 128–159 add ledges and 160–223 pair fingertip materials. From 224 "
            "the second obstruction also determines which seat is deeper. From 288 limit "
            "sustained axial force and torque on the guide. " + scoring
        )
        return 0
    if task == "reversing-rail":
        print(
            "\nUse --interface servo --camera-only for a model or custom policy. "
            "Probe the drive and watch the front carriage. Add --motion-pair for "
            "two side exposures 40 ms apart. Seeds 32–63 introduce an 8 mm drive slot. "
            "Seeds 64–95 require a visit to an amber index before reversing. "
            "Seeds 96–127 cross two internal ballast positions with two return "
            "clearances. Use groups of four starting with 96 97 98 99. "
            "Seeds 128–159 require swinging the load over a physical hurdle. " + scoring
        )
        return 0
    if task == "pendulum-dock":
        print(
            "\nUse --interface servo --camera-only for a model or custom policy. "
            "Each command specifies seven joint targets, jaw aperture and duration. "
            "The two RGB views show the grasp and the moving index. "
            "Use --seeds 32 33 for the contact timer and coarser finger sensors. "
            "Use --seeds 64 65 for the same pair with displaced cameras. "
            "Use --seeds 96 97 for a concealed damper with angular free play. "
            "Seeds 98 99 shorten the level 3 contact deadline to 1720 ms. "
            "Add --motion-pair to observe 40 ms of side-view motion. "
            "Use --camera-noise bright, dim or dim-blur to test camera sensitivity. "
            "Use --policy reference for a privileged calibration on the first pair. " + scoring
        )
        return 0
    print(
        "\nUse --model codex/gpt-6.3-astra or --model PROVIDER/MODEL for an agent. "
        f"{intro}--interface joints accepts "
        "seven joint angles in radians, jaw opening in mm and duration in ms. --interface servo omits IK waypoints and gives a local Jacobian. All modes "
        "report measured poses and joint feedback. Use --images never to omit RGB. "
        "Use --renderer cycles for ray-traced policy RGB with local Blender."
        + (
            " Add --domino-profile impact-v1 for 0.5 ms contact integration."
            " Add --camera inspection for simultaneous top, side and front RGB."
            if task == "domino-fork"
            else ""
        )
        + (
            " Covered Spring Latch also supports --renderer workshop, stereo or benchpair and --pad-monitor report, guard or force."
            " Use seeds 160–183 at level 1 for two concealed channels in series."
            " Seeds 192–209 narrow the openings and add a third depth to each channel."
            if task == "spring-latch"
            else ""
        )
        + "\n--policy reference uses a privileged plan. Custom policies use --policy path.py:name "
        "or --policy exec:COMMAND. Add --rgb for custom policies. "
        f"Use --camera-only to omit numeric object measurements. {scoring}"
    )
    return 0


def _cases(task, seeds):
    if task not in TASKS or not isinstance(seeds, list) or not seeds:
        raise ValueError("Invalid Lab task or seed list")
    if any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative integer seeds")
    return [f"{task}-{s:04d}" for s in seeds]


def _options(args):
    grasped = getattr(args, "start_grasped", False)
    named_joints = getattr(args, "named_joints", False)
    if named_joints:
        if not args.model or args.interface not in (None, "servo"):
            raise ValueError("--named-joints requires --model and --interface servo")
        args.interface = "servo"
    camera_noise = None
    if getattr(args, "camera_noise", None):
        from . import dock_sensor

        if args.task not in DOCK_TASKS or not (args.model or ":" in (args.policy or "")):
            raise ValueError(
                "Camera noise requires a Pendulum Dock or Reversing Rail model or custom policy"
            )
        camera_noise = {"profile": args.camera_noise, "seed": args.noise_seed or 0}
        dock_sensor.validate(camera_noise)
    motion_pair = getattr(args, "motion_pair", False)
    if motion_pair and (
        args.task not in DOCK_TASKS or not (args.model or ":" in (args.policy or ""))
    ):
        raise ValueError(
            "--motion-pair needs a Pendulum Dock or Reversing Rail model or custom policy"
        )
    if grasped:
        args.interface = args.interface or "servo"
        if args.task != "moving-catch" or args.interface != "servo" or not args.camera_only:
            raise ValueError(
                "--start-grasped needs Moving Catch, --interface servo and --camera-only"
            )
    if args.task == "bayonet" and not (args.model or ":" in (args.policy or "")):
        raise ValueError("Bayonet requires a model or custom servo policy")
    if args.task == "flywheel" and not (args.model or ":" in (args.policy or "")):
        raise ValueError("Flywheel requires a model or custom servo policy")
    if args.task == "scale-transfer" and not (args.model or ":" in (args.policy or "")):
        raise ValueError("Scale Transfer requires a model or custom servo policy")
    if args.task in SERVO_TASKS and (args.model or ":" in (args.policy or "")):
        args.interface = args.interface or "servo"
        if args.interface != "servo" or not args.camera_only:
            raise ValueError("These agents require --interface servo --camera-only")
    if args.task in EXPERIMENTS:
        if args.interface == "hybrid":
            raise ValueError("This experiment requires numeric joint commands")
        args.interface = args.interface or "joints"
    if args.models or args.robots:
        raise ValueError("Use one --model and the default Panda on Lab tasks")
    custom = bool(args.policy and ":" in args.policy)
    if args.model:
        if args.policy not in (None, "agent") or "/" not in args.model:
            raise ValueError("Use --model PROVIDER/MODEL without a separate policy")
    elif not custom and args.policy != "reference":
        raise ValueError("Select --model PROVIDER/MODEL, --policy reference or a custom policy")
    if args.level is not None and args.level > 3:
        raise ValueError("Use --level 1, 2 or 3 for Lab tasks")
    if args.split != "smoke":
        raise ValueError("Use --seeds for custom Lab episodes. The default is seed 0")
    if args.max_calls is not None and args.max_calls < 1:
        raise ValueError("--max-calls must be positive")
    if args.robot not in (None, "panda") or any(
        (args.base_link, args.ee_link, args.home, args.urdf, args.pairing, args.passive_pitch)
    ):
        raise ValueError("Lab tasks currently support only --robot panda")
    if any(
        (
            args.name and not custom,
            args.track,
            args.prompt is not None,
            args.prompt_file,
            args.occlusion != "none",
            args.maze != "classic",
            args.timeout != 60 and not custom,
        )
    ):
        raise ValueError("Lab uses its own task prompt, camera, action track and timeout")
    if args.images == "on-demand" or (
        args.images == "never" and (args.rgb or args.save_frames or args.camera_only)
    ):
        raise ValueError("Choose --images always or --images never without RGB options")
    domino_profile = getattr(args, "domino_profile", None)
    if domino_profile is not None:
        domino.validate(domino_profile, args.task)
    inspection = getattr(args, "camera", None) == "inspection"
    if getattr(args, "camera", None):
        if not domino_profile or not inspection:
            raise ValueError("Use --camera inspection with --domino-profile impact-v1")
        if not (args.model or custom) or args.images == "never":
            raise ValueError("Domino Fork inspection requires a policy receiving RGB")
    if args.renderer and (
        args.images == "never"
        or not (
            args.model
            or (
                custom
                and (
                    inspection
                    or args.camera_only
                    or args.rgb
                    or args.save_frames
                    or args.images == "always"
                )
            )
        )
    ):
        raise ValueError("--renderer requires a policy receiving RGB")
    if not (args.model or custom) and any(
        (args.max_calls, args.base_url, args.images, args.rgb, args.save_frames, args.camera_only)
    ):
        raise ValueError("Lab camera and API options require --model")
    if args.base_url and not (args.model or "").startswith("compatible/"):
        raise ValueError("Use --base-url with compatible/ models only")
    seeds = args.seeds or _default_seeds(args.task)
    ids = _cases(args.task, seeds)
    palm_profile = getattr(args, "palm_profile", None)
    if palm_profile is not None:
        palm.validate(palm_profile, args.task, min(seeds))
    if args.task == "scale-transfer":
        from .scale_transfer import condition

        if len({condition(seed) for seed in seeds}) > 1:
            raise ValueError("Run distinct Scale Transfer conditions separately")
    if args.task == "bayonet" and args.renderer in GUIDE_VIEWS and min(seeds) < 128:
        raise ValueError("Enclosed Bayonet guides require seeds from 128")
    if args.task == "bayonet" and len({bayonet_condition(seed) for seed in seeds}) > 1:
        raise ValueError("Run distinct Bayonet conditions separately")
    if args.task == "flywheel" and len({flywheel_condition(seed) for seed in seeds}) > 1:
        raise ValueError("Run distinct Flywheel conditions separately")
    if args.task == "reversing-rail":
        from .reversing_rail import condition

        if len({condition(s) for s in seeds}) > 1:
            raise ValueError("Run direct, slotted, shuttle, ballast and hurdle trials separately")
    if args.task == "pendulum-dock":
        from . import dock_damper
        from .pendulum_dock import CONTACT_START
        from .pendulum_optics import shifted

        if min(seeds) < CONTACT_START <= max(seeds):
            raise ValueError("Run contact-timed and displacement-timed trials separately")
        if len({shifted(seed) for seed in seeds}) > 1:
            raise ValueError("Run fixed and displaced camera trials separately")
        if len({dock_damper.condition(seed) for seed in seeds}) > 1:
            raise ValueError("Run the concealed damper trials separately")
    two_stage = False
    if args.task == "spring-latch":
        from .keeper import cohort, stages

        lids = [stages(seed, args.level or 1) for seed in seeds]
        two_stage = lids[0] == 2
        if (args.pad_monitor or args.renderer in KEEPER_CAMERAS) and not (
            all(lids) and (custom or args.model)
        ):
            raise ValueError("Use a covered Spring Latch servo policy for the selected sensor")
        if any(lids):
            if not all(lids):
                raise ValueError("Run covered and open Spring Latch cases separately")
            if len(set(lids)) != 1:
                raise ValueError("Run one-stage and two-stage Spring Latch cases separately")
            if len({len(cohort(seed, args.level or 1)) for seed in seeds}) != 1:
                raise ValueError("Run precision and standard openings separately")
            if custom or args.model:
                if not args.camera_only or args.interface != "servo":
                    raise ValueError(
                        "Covered Spring Latch requires --interface servo --camera-only"
                    )
            else:
                args.interface = args.interface or "joints"
                if args.interface != "joints":
                    raise ValueError("Use --interface joints for the privileged reference")
    if args.task == "keyhole-track" and (custom or args.model) and not args.camera_only:
        from .keyhole_track import enclosed

        if any(enclosed(seed) for seed in seeds):
            raise ValueError("Enclosed key trials require --camera-only to hide key pose")
    if args.task == "moving-catch" and (custom or args.model) and not args.camera_only:
        from .moving_catch import chute_index

        if any(chute_index(seed) is not None for seed in seeds):
            raise ValueError("Timed chute trials require --camera-only to hide carriage state")
    sample = build(args.task, seeds[0], args.level or 1)
    budget = sample.budget
    if args.interface == "servo" and not (custom or args.model):
        raise ValueError("Servo mode requires a model or custom policy.")
    if args.interface in ("joints", "servo"):
        budget *= max(map(len, sample.skills.values()), default=1)
    label = args.model or "reference"
    if custom:
        label = "custom/" + _policy_label(args.policy, args.name)
    return {
        "protocol": PROTOCOL,
        "version": __version__,
        "task": args.task,
        "title": TASKS[args.task][0],
        "robot": "panda",
        "level": args.level or 1,
        "interface": args.interface or "hybrid",
        **({"joint_profile": RATED} if getattr(args, "rated_joints", False) else {}),
        **({"named_joints": True} if named_joints else {}),
        "renderer": args.renderer or "mujoco",
        **({"hand_load_profile": True} if two_stage else {}),
        **({"pad_monitor": args.pad_monitor} if args.pad_monitor else {}),
        **({"fitted_pads": True} if getattr(args, "fitted_pads", False) else {}),
        **({"palm_profile": palm_profile} if palm_profile else {}),
        **({"domino_profile": domino_profile, "inspection": inspection} if domino_profile else {}),
        "camera_only": args.camera_only,
        "seeds": seeds,
        "case_ids": ids,
        "budget": budget,
        "policy": label,
        "custom": custom,
        **({"start_grasped": True} if grasped else {}),
        **({"motion_pair": True} if motion_pair else {}),
        **({"camera_noise": camera_noise} if camera_noise else {}),
        "rgb": bool(
            (args.model and args.images != "never")
            or inspection
            or args.camera_only
            or args.rgb
            or args.images == "always"
            or args.save_frames
        ),
        "max_calls": args.max_calls
        or (budget if custom or two_stage or args.task in SERVO_TASKS else 3),
    }


def _domino_record(row, folder=None):
    domino.validate(row["domino_profile"], row["task"])
    if type(row.get("inspection")) is not bool or (
        row["inspection"] and (not row["rgb"] or not row["calls"])
    ):
        raise ValueError("Invalid Domino Fork camera record")
    if row.get("integration_ms") != row["step_ms"] / 4:
        raise ValueError("Invalid Domino Fork integration step")
    # Custom policies receive top RGB only unless inspection is enabled.
    expected = 3 if row["inspection"] else (1 if row["model"].startswith("custom/") else 2)
    for call in row["calls"]:
        hashes = call.get("image_sha256", [])
        step = call.get("action_index")
        if (
            type(step) is not int
            or not 0 <= step <= len(row["trajectory"])
            or not isinstance(hashes, list)
            or len(hashes) != (expected if row["rgb"] else 0)
            or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or len(set(hashes)) != len(hashes)
        ):
            raise ValueError("Invalid Domino Fork camera record")
        # Published archives may include only a subset of the original views.
        if folder is not None:
            for index, digest in enumerate(hashes):
                image = folder / f"observation-{step}-{index}.png"
                if image.exists() and sha256(image.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Domino Fork camera hash mismatch for {image.name}")


def _summary(rows, *, hand_load_profile=True):
    first = rows[0]
    for row in rows:
        if "palm_profile" in row:
            palm.validate(row["palm_profile"], row["task"], row["seed"])
        if row.get("palm_profile") != first.get("palm_profile"):
            raise ValueError("Score distinct Panda palm profiles separately")
        if "domino_profile" in row:
            _domino_record(row)
        if row.get("domino_profile") != first.get("domino_profile") or (
            row.get("task") == "domino-fork"
            and row.get("inspection", False) != first.get("inspection", False)
        ):
            raise ValueError("Score distinct Domino Fork profiles and camera sets separately")
    if any("joint_profile" in row for row in rows) and any(
        row.get("joint_profile") != RATED for row in rows
    ):
        raise ValueError("Unknown or mixed Panda joint profiles")
    if any(row.get("named_joints") != first.get("named_joints") for row in rows):
        raise ValueError("Score named joint and vector replies separately")
    if first["task"] == "bayonet":
        if len({bayonet_condition(row["seed"]) for row in rows}) != 1:
            raise ValueError("Score distinct Bayonet conditions separately")
        if any(
            (row.get("sensor_profile") == "bayonet-load-v1") != (row["seed"] >= 64) for row in rows
        ):
            raise ValueError("Incompatible Bayonet load profile")
    if first["task"] == "scale-transfer":
        from .scale_transfer import PROFILE, condition

        if len({condition(row["seed"]) for row in rows}) > 1:
            raise ValueError("Score distinct Scale Transfer conditions separately")

        if any(row.get("sensor_profile") != PROFILE for row in rows):
            raise ValueError("Incompatible Scale Transfer sensor profile")
    if first["task"] == "flywheel":
        from .flywheel import PROFILE, TWIST

        if len({flywheel_condition(row["seed"]) for row in rows}) != 1:
            raise ValueError("Score distinct Flywheel conditions separately")
        profile = TWIST if flywheel_condition(first["seed"]) in CROSSED else PROFILE
        if any(row.get("sensor_profile") != profile for row in rows):
            raise ValueError("Incompatible Flywheel sensor profile")
    if first["task"] == "pendulum-dock":
        from . import dock_damper
        from .pendulum_dock import CONTACT_PROFILE, CONTACT_START
        from .pendulum_optics import shifted

        if len({shifted(row["seed"]) for row in rows}) > 1:
            raise ValueError("Score fixed and displaced camera trials separately")
        if len({dock_damper.condition(row["seed"]) for row in rows}) > 1:
            raise ValueError("Score the concealed damper trials separately")
        if any(
            (row["seed"] >= CONTACT_START) != (first["seed"] >= CONTACT_START)
            or row.get("sensor_profile")
            != (CONTACT_PROFILE if row["seed"] >= CONTACT_START else None)
            for row in rows
        ):
            raise ValueError("Mixed or incompatible Pendulum Dock timers")
    if first["task"] in DOCK_TASKS:
        if any(row.get("motion_pair") != first.get("motion_pair") for row in rows):
            raise ValueError("Score single and paired side exposures separately")
        if any(row.get("camera_noise") != first.get("camera_noise") for row in rows):
            raise ValueError("Score distinct camera noise settings separately")
    if first["task"] == "reversing-rail":
        from .pendulum_dock import CONTACT_PROFILE
        from .reversing_rail import condition

        if len({condition(r["seed"]) for r in rows}) > 1:
            raise ValueError("Score direct, slotted, shuttle, ballast and hurdle trials separately")
        if any(row.get("sensor_profile") != CONTACT_PROFILE for row in rows):
            raise ValueError("Incompatible Reversing Rail timer")
    if any(row.get("fitted_pads") != first.get("fitted_pads") for row in rows):
        raise ValueError("Score standard and fitted Panda pads separately")
    if any(row.get("pad_monitor") != first.get("pad_monitor") for row in rows):
        raise ValueError("Score different pad monitor settings separately")
    if any(row.get("setup_steps", 0) != first.get("setup_steps", 0) for row in rows):
        raise ValueError("Score grasped starts separately from full episodes")
    succeeded = sum(row["success"] for row in rows)
    result = {
        "protocol": PROTOCOL,
        "task": first["task"],
        "level": first["level"],
        "robot": "panda",
        "interface": first["interface"],
        "policy": first["model"],
        "privileged": first["model"] == "reference",
        "rgb": first["rgb"],
        **(
            {
                "renderer": first["renderer"] if first["rgb"] else None,
                "camera_only": first["camera_only"],
            }
            if "camera_only" in first
            else {}
        ),
        "episodes": len(rows),
        "successes": succeeded,
        "metric": "episode_success_percent",
        "score": round(100 * succeeded / len(rows), 4),
        "outcomes": dict(Counter(r["reason"] for r in rows)),
        "calls": sum(len(r["calls"]) for r in rows),
        **({"setup_steps": first["setup_steps"]} if "setup_steps" in first else {}),
    }
    if first["task"] == "pendulum-dock" and shifted(first["seed"]):
        result["camera_mount"] = "displaced"
    if first["task"] == "flywheel":
        result["sensor_profile"] = first["sensor_profile"]
        result["condition"] = flywheel_condition(first["seed"])
    if first["task"] == "scale-transfer":
        result["sensor_profile"] = first["sensor_profile"]
        if first["seed"] >= 16:
            result["condition"] = condition(first["seed"])
    if first["task"] == "bayonet" and first["seed"] >= 64:
        result["sensor_profile"] = first["sensor_profile"]
        if first["seed"] >= 88:
            result["condition"] = bayonet_condition(first["seed"])
    if first["task"] == "reversing-rail":
        if condition(first["seed"]) == "slotted":
            result["slot_mm"] = 8
        elif condition(first["seed"]) in ("shuttle", "ballast", "hurdle"):
            result["transmission"] = condition(first["seed"])
    if first["task"] == "pendulum-dock" and dock_damper.condition(first["seed"]):
        result["damper"] = dock_damper.condition(first["seed"])
    if first.get("motion_pair"):
        result["motion_pair"] = True
    if first.get("named_joints"):
        result["named_joints"] = True
    if first.get("joint_profile"):
        result["joint_profile"] = RATED
    if first.get("fitted_pads"):
        result["fitted_pads"] = True
    if first.get("palm_profile"):
        result["palm_profile"] = first["palm_profile"]
    if first.get("domino_profile"):
        result.update(domino_profile=first["domino_profile"], inspection=first["inspection"])
    if first.get("camera_noise"):
        result["camera_noise"] = first["camera_noise"]
    if first["task"] == "scale-transfer" and result.get("condition") in ("gimbal", "planar"):
        from .gimbal import score

        result.update(score(rows))
    elif first["task"] in EXPERIMENTS:
        by_seed = {row["seed"]: row["success"] for row in rows}
        pairs = {seed // 2 for seed in by_seed}
        solved = sum(bool(by_seed.get(2 * i) and by_seed.get(2 * i + 1)) for i in pairs)
        result.update(
            metric="both_twins_success_percent",
            pairs=len(pairs),
            incomplete_pairs=2 * len(pairs) - len(by_seed),
            pairs_solved=solved,
            score=round(100 * solved / len(pairs), 4),
        )
        if first["task"] == "flywheel" and result["condition"] in CROSSED:
            groups = {seed // 4 for seed in by_seed}
            solved = sum(all(by_seed.get(4 * i + j) for j in range(4)) for i in groups)
            result.update(
                metric="all_four_bearings_percent",
                bearing_groups=len(groups),
                groups_solved=solved,
                missing=4 * len(groups) - len(by_seed),
                score=round(100 * solved / len(groups), 4),
            )
        if first["task"] == "scale-transfer" and first["seed"] >= 16:
            groups = {seed // 4 for seed in by_seed}
            solved = sum(all(by_seed.get(4 * i + j) for j in range(4)) for i in groups)
            result.update(
                metric="all_four_loads_percent",
                load_groups=len(groups),
                groups_solved=solved,
                missing=4 * len(groups) - len(by_seed),
                score=round(100 * solved / len(groups), 4),
            )
        if result.get("transmission") == "ballast":
            groups = {seed // 4 for seed in by_seed}
            result.update(
                ballast_groups=len(groups),
                groups_solved=sum(all(by_seed.get(4 * i + j) for j in range(4)) for i in groups),
                missing=4 * len(groups) - len(by_seed),
            )
    if first["task"] == "spring-latch":
        from .keeper import cohort, stages

        stage_counts = {stages(row["seed"], row["level"]) for row in rows}
        if len(stage_counts) != 1:
            raise ValueError("Score different Spring Latch fixtures separately")
        if stage_counts == {2}:
            solved_seeds = {row["seed"] for row in rows if row["success"]}
            groups = {cohort(row["seed"], row["level"]) for row in rows}
            sizes = {len(group) for group in groups}
            if len(sizes) != 1:
                raise ValueError("Score precision and standard openings separately")
            size = sizes.pop()
            label = {4: "quartets", 6: "comparisons", 9: "matrices"}[size]
            result.update(
                stages=2,
                missing=size * len(groups) - len(rows),
            )
            result[label] = len(groups)
            result[label + "_solved"] = sum(solved_seeds.issuperset(group) for group in groups)
        if stage_counts == {2} and hand_load_profile:
            # Retain exact recorded breakpoints as well as a few readable
            # counts. The diagnostic never interrupts or rescales an action.
            peaks = sorted(row["physics"]["peak_hand_force_n"] for row in rows if row["success"])
            result["success_peaks_n"] = peaks
            result["successes_at_or_below_n"] = {
                str(limit): sum(peak <= limit for peak in peaks) for limit in (10, 15, 20, 30, 50)
            }
    if first["task"] == "load-share":
        from .load_share import result as load_result

        result["pier_loads"] = [load_result(row) for row in rows]
    if first.get("pad_monitor"):
        result["pad_monitor"] = first["pad_monitor"]
        result["interruptions"] = sum(
            stroke["after"]["pads"]["interruption"] is not None
            for row in rows
            for stroke in row["trajectory"]
        )
    if first["task"] == "inertial-trim":
        from .inertial_trim import result as trim_result

        result["rail_loads"] = [trim_result(row) for row in rows]
    return result


def _effort(rows, *, peak_n=None, impulse_ns=None, sim_s=None):
    """Recount successes under simultaneous limits without changing any verdict."""
    limits = {"peak_n": peak_n, "impulse_ns": impulse_ns, "sim_s": sim_s}
    limits = {name: value for name, value in limits.items() if value is not None}
    if not limits:
        return None
    if any(not math.isfinite(value) or value < 0 for value in limits.values()):
        raise ValueError("Use finite, nonnegative hand load, impulse and time limits")
    matches = []
    for row in rows:
        readings = {
            "peak_n": row["physics"].get("peak_hand_force_n"),
            "impulse_ns": row.get("normal_impulse_ns"),
            "sim_s": row["physics"].get("seconds"),
        }
        for key in limits:
            value = readings[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Missing or invalid {key} in episode {row['seed']}")
        if row["success"] and all(readings[k] <= v for k, v in limits.items()):
            matches.append(row["seed"])
    return {"limits": limits, "successes": len(matches), "seeds": matches}


def _show(result, as_json):
    if as_json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        access = "   /   privileged plan" if result["privileged"] else ""
        if result.get("pad_monitor"):
            access += f"   /   pad monitor {result['pad_monitor']} ({result['interruptions']} interruptions)"
        if result.get("motion_pair"):
            access += "   /   side exposures 40 ms apart"
        if result.get("named_joints"):
            access += "   /   named joints"
        if result.get("joint_profile"):
            access += "   /   rated joints"
        if result.get("fitted_pads"):
            access += "   /   fitted Panda pads"
        if result.get("palm_profile"):
            access += f"   /   palm {result['palm_profile']}"
        if result.get("domino_profile"):
            access += f"   /   {result['domino_profile']}"
            if result["inspection"]:
                access += "   /   top, side and front"
        if result.get("camera_noise"):
            noise = result["camera_noise"]
            access += f"   /   {noise['profile']} camera, noise seed {noise['seed']}"
        if "setup_steps" in result:
            access += f"   /   grasped start ({result['setup_steps']} setup commands)"
        print(
            f"Lab   /   {result['task']}   /   level {result['level']}   /   "
            f"Panda   /   {result['interface']}   /   {result['policy']}{access}"
        )
        print(
            f"Lab score {result['score']:g}/100   Episodes solved "
            f"{result['successes']}/{result['episodes']}   Model calls {result['calls']}"
        )
        if "gimbal_groups" in result:
            print(
                f"Both masses and all four offsets   {result['groups_solved']}/{result['gimbal_groups']}"
                f"   Missing episodes {result['missing']}"
            )
        if "load_groups" in result:
            print(
                f"Both masses and offsets   {result['groups_solved']}/{result['load_groups']}"
                f"   Missing episodes {result['missing']}"
            )
        if "bearing_groups" in result:
            print(
                f"All four bearings   {result['groups_solved']}/{result['bearing_groups']}"
                f"   Missing episodes {result['missing']}"
            )
        if "ballast_groups" in result:
            print(
                f"Both loads and clearances   {result['groups_solved']}/{result['ballast_groups']}"
                f"   Missing episodes {result['missing']}"
            )
        if "quartets" in result:
            print(
                f"Two-stage latch   Complete quartets solved {result['quartets_solved']}/{result['quartets']}   Missing episodes {result['missing']}"
            )
        if "comparisons" in result:
            print(
                f"Gauge comparator   Complete six-case sets solved {result['comparisons_solved']}/{result['comparisons']}   Missing episodes {result['missing']}"
            )
        if "matrices" in result:
            print(
                f"Precision latch   Complete 3 × 3 matrices solved {result['matrices_solved']}/{result['matrices']}   Missing episodes {result['missing']}"
            )
        if "successes_at_or_below_n" in result:
            print(
                "Solved by peak hand load   "
                + "   ".join(
                    f"≤{limit} N {count}/{result['episodes']}"
                    for limit, count in result["successes_at_or_below_n"].items()
                )
            )
        if "effort" in result:
            effort = result["effort"]
            units = {"peak_n": "N peak", "impulse_ns": "N s impulse", "sim_s": "s elapsed"}
            limits = ", ".join(f"≤{v:g} {units[k]}" for k, v in effort["limits"].items())
            print(f"Solved within limits   {effort['successes']}/{result['episodes']}   {limits}")
        if "pairs" in result:
            print(
                f"Both twins solved {result['pairs_solved']}/{result['pairs']}   "
                f"Incomplete pairs {result['incomplete_pairs']}"
            )
        for reading in result.get("pier_loads", []):
            print(
                f"Seed {reading['seed']}   Pier carried {reading['load_percent']:.2f}%   "
                f"Target {reading['target_percent']:g}%   Error {reading['error_pp']:+.2f} pp"
            )
        for reading in result.get("rail_loads", []):
            print(
                f"Seed {reading['seed']}   Right bearing {reading['load_percent']:.2f}%   "
                f"Target {reading['target_percent']:g}%   Slider X {reading['slider_mm']:+.2f} mm"
            )
        print("Outcomes  " + ", ".join(f"{n} {k}" for k, n in result["outcomes"].items()))
    return int(bool(result["outcomes"].get("invalid_action")))


class _Callback:
    """Keep policy-owned memory separate from the task and recorded history."""

    def __init__(self, policy):
        self.policy = policy

    def act(self, obs):
        return deepcopy(self.policy.act(deepcopy(obs)))


def evaluate(args):
    from reasoning_bench.live import LiveViewer

    manifest = _options(args)
    folder = args.out or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"Choose an empty output directory. {folder} contains existing files")
    print(f"Run directory   {folder}", file=sys.stderr)
    dump(folder / "run.json", manifest)
    rows = []
    with (
        closing(load_policy(args.policy, timeout=args.timeout))
        if manifest["custom"]
        else nullcontext() as policy,
        closing(LiveViewer(manifest)) if args.live else nullcontext() as viewer,
    ):
        for seed, case in zip(manifest["seeds"], manifest["case_ids"], strict=True):
            target = folder / case
            if policy:
                policy.reset()
            row = run(
                args.task,
                seed,
                manifest["level"],
                model=manifest["policy"],
                interface=manifest["interface"],
                named_joints=manifest.get("named_joints", False),
                joint_profile=manifest.get("joint_profile"),
                calls=manifest["max_calls"],
                rgb=manifest["rgb"],
                renderer=manifest["renderer"],
                fitted_pads=manifest.get("fitted_pads", False),
                palm_profile=manifest.get("palm_profile"),
                domino_profile=manifest.get("domino_profile"),
                inspection=manifest.get("inspection", False),
                pad_monitor=manifest.get("pad_monitor"),
                camera_only=manifest["camera_only"],
                start_grasped=manifest.get("start_grasped", False),
                motion_pair=manifest.get("motion_pair", False),
                camera_noise=manifest.get("camera_noise"),
                folder=target if args.save_frames else None,
                base_url=args.base_url,
                viewer=viewer,
                policy=_Callback(policy) if policy else None,
            )
            if not args.save_frames:
                dump(target / "episode.json", row)
            rows.append(row)
            if not args.json:
                print(
                    f"[{len(rows)}/{len(manifest['seeds'])}] {case}   {row['reason']}   "
                    f"{len(row['trajectory'])} actions   {row['physics']['seconds']}s",
                    file=sys.stderr,
                )
    summary = _summary(rows, hand_load_profile=manifest.get("hand_load_profile", False))
    dump(folder / "summary.json", summary)
    return _show(summary, args.json)


def _read(file):
    return read_record(file.read_text(encoding="utf-8"))


def is_lab(folder):
    for name in ("run.json", "episode.json"):
        file = folder / name
        if file.is_file():
            return _read(file).get("protocol") == PROTOCOL
    return False


def _logs(folder):
    """Read CLI runs or individual episodes saved by the design loop."""
    if not (folder / "run.json").exists():
        row = _read(folder / "episode.json")
        if "domino_profile" in row:
            _domino_record(row, folder)
        return {f"{row['task']}-{row['seed']:04d}": row}
    manifest = _read(folder / "run.json")
    cases = _cases(manifest["task"], manifest["seeds"])
    if cases != manifest["case_ids"] or manifest["robot"] != "panda":
        raise ValueError("Invalid Lab case list or robot")
    rows = {}
    for seed, case in zip(manifest["seeds"], cases, strict=True):
        row = _read(folder / case / "episode.json")
        if ("joint_profile" in manifest or "joint_profile" in row) and (
            manifest.get("joint_profile") != RATED or row.get("joint_profile") != RATED
        ):
            raise ValueError(f"Joint profile mismatch for {case}")
        if (
            manifest["task"] in SERVO_TASKS
            and manifest["policy"] != "reference"
            and (
                manifest["interface"] != "servo"
                or manifest["camera_only"] is not True
                or manifest["rgb"] is not True
            )
        ):
            raise ValueError(f"Invalid servo camera access for {case}")
        if row.get("fitted_pads") is not manifest.get("fitted_pads"):
            raise ValueError(f"Fingertip profile mismatch for {case}")
        if ("palm_profile" in manifest or "palm_profile" in row) and (
            manifest.get("palm_profile") != palm.PROFILE or row.get("palm_profile") != palm.PROFILE
        ):
            raise ValueError(f"Palm profile mismatch for {case}")
        if ("domino_profile" in manifest or "domino_profile" in row) and (
            manifest.get("domino_profile") != domino.PROFILE
            or row.get("domino_profile") != domino.PROFILE
            or manifest["task"] != "domino-fork"
            or type(manifest.get("inspection")) is not bool
            or row.get("inspection") is not manifest["inspection"]
        ):
            raise ValueError(f"Domino Fork profile mismatch for {case}")
        if "domino_profile" in row:
            _domino_record(row, folder / case)
        if row.get("motion_pair") != manifest.get("motion_pair"):
            raise ValueError(f"Side exposure protocol mismatch for {case}")
        if row.get("named_joints") is not manifest.get("named_joints") or (
            "named_joints" in manifest
            and (
                manifest["named_joints"] is not True
                or manifest["interface"] != "servo"
                or manifest["custom"]
                or manifest["max_calls"] != row["max_calls"]
            )
        ):
            raise ValueError(f"Named joint protocol mismatch for {case}")
        if row.get("camera_noise") != manifest.get("camera_noise"):
            raise ValueError(f"Camera noise mismatch for {case}")
        if row.get("pad_monitor") != manifest.get("pad_monitor"):
            raise ValueError(f"Pad monitor mismatch for {case}")
        if manifest.get("renderer") in KEEPER_CAMERAS or manifest.get("pad_monitor"):
            from .keeper import covered

            if not (
                manifest["task"] == "spring-latch"
                and covered(seed, manifest["level"])
                and manifest["policy"] != "reference"
                and manifest.get("pad_monitor") in (None, "report", "guard", "force")
            ):
                raise ValueError(f"Invalid covered Spring Latch sensor for {case}")
        if manifest["task"] == "spring-latch":
            from .keeper import covered

            if (
                covered(seed, manifest["level"])
                and manifest["policy"] != "reference"
                and (
                    manifest["interface"] != "servo"
                    or manifest.get("camera_only") is not True
                    or manifest["rgb"] is not True
                )
            ):
                raise ValueError(f"Invalid covered Spring Latch access for {case}")
        expected = {k: manifest[k] for k in ("protocol", "task", "level", "interface", "rgb")}
        expected.update(seed=seed, model=manifest["policy"], step_ms=2.0)
        if row.get("renderer", "mujoco") != manifest.get("renderer", "mujoco"):
            raise ValueError(f"Lab renderer mismatch for {case}")
        if row.get("camera_only", False) != manifest.get("camera_only", False):
            raise ValueError(f"Lab camera access mismatch for {case}")
        if bool(row.get("setup_steps")) != manifest.get("start_grasped", False):
            raise ValueError(f"Lab start condition mismatch for {case}")
        if canonical({k: row[k] for k in expected}) != canonical(expected):
            raise ValueError(f"Lab metadata mismatch for {case}")
        rows[case] = row
    return rows


def _zero_sign(value):
    """Zero velocity can round to either +0.0 or -0.0 in the solver."""
    if type(value) is float and value == 0:
        return 0.0
    if isinstance(value, dict):
        return {k: _zero_sign(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_zero_sign(v) for v in value]
    return value


def _verify(case, row, video):
    is_named = row.get("named_joints", False)
    if "domino_profile" in row:
        _domino_record(row)
    if (
        row["task"] == "scale-transfer"
        and row["seed"] >= 80
        and row["model"] != "reference"
        and (
            not row.get("camera_only")
            or not row["calls"]
            or any(len(call["image_sha256"]) != 3 for call in row["calls"])
        )
    ):
        raise ValueError(f"Expected three Gimbal views for {case}")
    if "named_joints" in row and (is_named is not True or not row["calls"]):
        raise ValueError(f"Invalid named joint record for {case}")
    if "motion_pair" in row:
        from .dock_exposure import INTERVAL_MS

        if (
            row["motion_pair"] is not True
            or row["task"] not in DOCK_TASKS
            or row["model"] == "reference"
            or not row["camera_only"]
            or not row["calls"]
            or any(
                len(call["image_sha256"]) != (3 if i else 2)
                or call.get("side_history_ms") != (INTERVAL_MS if i else None)
                for i, call in enumerate(row["calls"])
            )
        ):
            raise ValueError(f"Invalid paired side exposures for {case}")
    commands = [record["action"] for record in row["trajectory"]]
    if row["interface"] != "hybrid" and any(not isinstance(cmd, list) for cmd in commands):
        raise ValueError(f"Non-joint command in {case}")
    extra = {"blueprint": row["blueprint"]} if row["task"] == "design" else {}
    with _record(video, "panda", row["task"]) as frame:
        measured = run(
            row["task"],
            row["seed"],
            row["level"],
            model=row["model"],
            dt=row["step_ms"] / 1000,
            replay_integration_ms=row.get("integration_ms", row["step_ms"]),
            replay_completion=row.get("completion", "release"),
            start_grasped=bool(row.get("setup_steps")),
            motion_pair=row.get("motion_pair", False),
            camera_noise=row.get("camera_noise"),
            pad_monitor=row.get("pad_monitor"),
            renderer=row.get("renderer", "mujoco"),
            fitted_pads=row.get("fitted_pads", False),
            palm_profile=row.get("palm_profile"),
            domino_profile=row.get("domino_profile"),
            inspection=row.get("inspection", False),
            joint_profile=row.get("joint_profile"),
            interface=row["interface"],
            named_joints=is_named,
            replay_calls=row["calls"] if is_named else None,
            calls=row.get("max_calls", 3),
            actions=commands,
            rgb=row["rgb"],
            on_frame=frame,
            **extra,
        )
    # A model can stop, submit an invalid reply or exhaust the request budget.
    # None of these decisions adds a physical command to the replay.
    if (
        not is_named
        and measured["reason"] == "plan_ended"
        and row["reason"]
        in (
            "stop",
            "call_limit",
            "invalid_action",
        )
    ):
        measured["reason"] = row["reason"]
    for field in (
        "scene",
        *(("joint_profile",) if "joint_profile" in row else ()),
        *(("fitted_pads",) if "fitted_pads" in row else ()),
        *(("palm_profile",) if "palm_profile" in row else ()),
        *(("domino_profile", "inspection") if "domino_profile" in row else ()),
        *(("setup_steps",) if "setup_steps" in row else ()),
        *(("passage",) if row["task"] == "keyhole-track" else ()),
        *(("lock",) if row["task"] == "bayonet" else ()),
        *(("coast",) if row["task"] == "flywheel" else ()),
        *(("transfer",) if row["task"] == "scale-transfer" else ()),
        *(("ride",) if row["task"] == "moving-catch" else ()),
        *(("journey",) if row["task"] in DOCK_TASKS else ()),
        *(
            ("sensor_profile",)
            if row["task"] in SERVO_TASKS and "sensor_profile" in measured
            else ()
        ),
        *(("rail_trace",) if row["task"] == "inertial-trim" else ()),
        *(k for k in ("support_loads", "normal_impulse_ns", "pad_history") if k in row),
        "prompt",
        "initial",
        "trajectory",
        "final",
        "physics",
        "reason",
        "success",
    ):
        if canonical(_zero_sign(row[field])) != canonical(_zero_sign(measured[field])):
            raise ValueError(f"Replay mismatch for {case} ({field})")


def inspect(args):
    logs = _logs(args.folder)
    rows = list(logs.values())
    if any(
        type(row["success"]) is not bool or row["success"] != (row["reason"] == "success")
        for row in rows
    ):
        raise ValueError("Invalid Lab outcome")
    # Older run manifests predate the optional load diagnostic. Reproduce
    # their full original summary on replay. Report can compute both formats.
    manifest_path = args.folder / "run.json"
    profile = args.command == "report" or (
        manifest_path.exists() and _read(manifest_path).get("hand_load_profile", False)
    )
    summary = _summary(rows, hand_load_profile=profile)
    if args.command == "report":
        effort = _effort(
            rows, peak_n=args.max_hand_n, impulse_ns=args.max_impulse_ns, sim_s=args.max_sim_s
        )
        if effort is not None:
            summary["effort"] = effort
        return _show(summary, args.json)
    selected = args.case
    video = getattr(args, "video", None)
    if video and selected is None:
        selected = next(iter(logs))
    if selected is not None:
        if selected not in logs:
            raise ValueError("Unknown Lab case. See run.json for case IDs")
        logs = {selected: logs[selected]}
    if args.command == "transcript":
        for case, row in logs.items():
            log = {
                k: row[k] for k in ("model", "prompt", "initial", "calls", "trajectory", "reason")
            }
            print(case, json.dumps(log, indent=2))
        return 0
    for case, row in logs.items():
        _verify(case, row, video)
    if (
        selected is None
        and (args.folder / "run.json").exists()
        and canonical(_read(args.folder / "summary.json")) != canonical(summary)
    ):
        raise ValueError("Saved Lab summary differs from replay")
    print(f"Verified {len(logs)} episode(s)" + (f"   {video}" if video else ""))
    return 0
