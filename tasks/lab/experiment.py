"""Reproducible, bounded model experiments with time-synchronized evidence."""

import io
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from PIL import Image

from . import agents, assembly, ballast_bridge, dock_sensor, domino, key_enclosure, palm, pucks
from . import named_joints as named
from .cameras import GUIDE_VIEWS, camera_data
from .catalog import DOCK_TASKS, SERVO_TASKS, build
from .core import RATED, Trial, frame_workbench
from .dock_exposure import INTERVAL_MS, DockExposure
from .keeper import KEEPER_CAMERAS, PAIRED_CAMERAS
from .optics import capture, light_workbench
from .pads import PadFeedback, TransientPads

BRIDGES = ("ballast-bridge", "load-share")
MOMENT_TASKS = (*BRIDGES, "inertial-trim")
CYCLES = ("cycles", "cycles-window", *GUIDE_VIEWS)


def dump(file, data):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".tmp")
    part.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    part.replace(file)


def picture(trial, camera="top", width=512):
    with mj.Renderer(trial.model, height=width, width=width) as r:
        frame_workbench(r, camera_data(trial), camera)
        if trial.design.soft_shadows:
            light_workbench(r.scene)
        buffer = io.BytesIO()
        rgb = capture(
            r, warmup_fill=trial.design.warmup_fill, soft_shadows=trial.design.soft_shadows
        )
        Image.fromarray(rgb).save(buffer, "PNG")
        return buffer.getvalue()


def sense(trial):
    d = trial.data
    joints = trial.arm.joint_state(d)
    if trial.design.sensor_profile in ("flywheel-twist-v1", "scale-transfer-v1"):
        # Match the camera encoder resolution in current and past observations.
        d = camera_data(trial)
        for field in ("qpos", "qvel"):
            joints[field] = [round(v, 4) or 0.0 for v in joints[field]]
    return {
        "measurements": trial.observe(),
        "tip_mm": (trial.arm.tip(d) * 1000).round(2).tolist(),
        "opening_mm": round(float(d.qpos[-2:].sum() * 1000), 2),
        **({"pads": trial.pad_monitor.readings(trial)} if trial.pad_monitor is not None else {}),
        "joints": joints,
        "remaining": trial.budget - trial.used,
    }


def telemetry(t):
    return {
        "seconds": round(float(t.data.time), 3),
        "warnings": int(t.data.warning.number.sum()),
        "peak_speed_ratio": round(float(t.peak_speed), 4),
        "penetration_mm": round(float(t.penetration * 1000), 4),
        "peak_hand_force_n": round(float(t.peak_force), 3),
        "contact_ms": round(t.contacts * t.dt * 1000),
        "final_hand_force_n": round(float(t.force), 4),
        "terminal_speed": round(float(np.max(abs(t.data.qvel[:-9]))), 5),
        "external": t.external,
    }


def support_loads(trial):
    """Resolve contact forces on each free part after release in world coordinates."""
    m, data = trial.model, trial.data
    ids = m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]
    weights = {int(i): float(-m.opt.gravity[2] * m.body_subtreemass[i]) for i in ids}
    reactions = dict.fromkeys(weights, 0.0)
    supports = {}
    force = np.zeros(6)
    for k, contact in enumerate(data.contact):
        a, b = m.geom_bodyid[contact.geom]
        # A free assembly can contain a constrained child. Only external
        # contacts contribute to its net vertical support.
        if m.body_rootid[a] in weights:
            a = m.body_rootid[a]
        if m.body_rootid[b] in weights:
            b = m.body_rootid[b]
        if a == b:
            continue
        if a not in weights and b not in weights:
            continue
        mj.mj_contactForce(m, data, k, force)
        # Contact coordinates express the force applied to the second body.
        z = float(contact.frame.reshape(3, 3)[:, 2] @ force[:3])
        for i, other, fz in ((a, b, -z), (b, a, z)):
            if i in weights:
                reactions[i] += fz
                if fz > 0.00001:
                    pair = (m.body(other).name, m.body(i).name)
                    supports[pair] = supports.get(pair, 0.0) + fz
    return {
        "weight_n": round(sum(weights.values()), 6),
        "max_relative_residual": round(
            max((abs(reactions[i] - w) / w for i, w in weights.items()), default=0.0), 6
        ),
        "vertical_contacts_n": [
            {"support": a, "part": b, "force_n": round(fz, 6)}
            for (a, b), fz in sorted(supports.items())
        ],
    }


def servo_observation(t):
    """Report a local geometric Jacobian. Do not query IK, goals or candidate motions."""
    data, arm = t.data, t.arm
    if t.design.sensor_profile in ("flywheel-twist-v1", "scale-transfer-v1"):
        data = camera_data(t)
    jac = np.zeros((6, t.model.nv))
    mj.mj_jac(t.model, data, jac[:3], jac[3:], arm.tip(data), arm.hand)
    jac[:3] *= 1000
    history = t.pads.history.copy() if t.pads else []
    coarse = t.design.sensor_profile in (
        "dock-contact-v1",
        "bayonet-load-v1",
        "flywheel-v1",
        "flywheel-twist-v1",
        "scale-transfer-v1",
    )
    if coarse:
        # Keep the original trace for the evaluator. Both model and Python
        # actors receive only the instrument-resolution readings.
        def reading(name, values):
            if name == "moment_y_nm":
                return round(values, 3) or 0.0
            if name == "yaw_impulse_mnms":
                return values
            return [round(v, 2 if name.endswith("_ns") else 1) or 0.0 for v in values]

        history = [{key: reading(key, value) for key, value in row.items()} for row in history]
    return {
        "jacobian_mm_rad_per_rad": jac[:, arm.velocities].round(5).tolist(),
        "tool_rotation_world": data.xmat[arm.hand].reshape(3, 3).round(6).tolist(),
        "joint_limits_rad": np.stack((arm.ik.low, arm.ik.high), axis=-1).round(6).tolist(),
        "finger_contact_n": round(float(t.force), 1 if coarse else 3),
        "pad_history": history,
    }


def joint_library(t, *, privileged=False):
    """Offer the same unranked IK waypoints for every option, independent of the goal."""
    library = {}
    paths = t.design.joint_skills or t.design.skills
    if privileged and t.design.reference_skills is not None:
        paths = t.design.reference_skills
    for name in sorted(paths):
        t.arm.ik.scratch.qpos[t.arm.axes] = t.arm.target
        waypoints = []
        yaw = t.design.reference_yaw.get(name) if privileged and t.design.reference_yaw else None
        if yaw is not None and len(yaw) != len(paths[name]):
            raise ValueError("Reference yaw must match the waypoint count")
        for i, (x, y, z, gap, ms) in enumerate(paths[name]):
            q = t.arm.solve(np.array([x, y, z]) / 1000)
            if yaw is not None:
                # The final Panda joint points down with the tool vertical.
                q = q.copy()
                q[6] -= yaw[i]
                if not t.arm.ik.low[6] <= q[6] <= t.arm.ik.high[6]:
                    raise ValueError("Reference wrist rotation exceeds Panda joint limits")
            waypoints.append([*q.round(6).tolist(), gap, ms])
        library[name] = waypoints
    t.arm.ik.scratch.qpos[t.arm.axes] = t.arm.target
    return library


def joint_options(t):
    """Name the intended tool coordinates of public templates on continuous placement tasks."""
    spec = {"waypoint_library": joint_library(t)}
    if t.design.template_hint:
        paths = t.design.joint_skills or t.design.skills
        spec["waypoint_xyz_mm"] = {
            name: [list(p[:3]) for p in path] for name, path in paths.items()
        }
    if t.pads is not None:
        spec["pad_history"] = t.pads.history.copy()
    return spec


def _public_state(state, camera_only):
    return {k: v for k, v in state.items() if not (camera_only and k == "measurements")}


def decision_request(t, history, interface, feedback, *, camera_only=False, named_joints=False):
    """Build the public text and action schema separately from camera evidence."""
    names = sorted(t.design.skills) if interface == "hybrid" else []
    schema = agents.record(
        skills={"type": "array", "items": agents.choice(names) if names else {"type": "string"}},
        joints={"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
    )
    spec = {
        "goal": t.design.prompt,
        "observation": _public_state(sense(t), camera_only),
        "history": [
            {"action": row["action"], "after": _public_state(row["after"], camera_only)}
            for row in history
        ],
        "available": names,
        "joint_limits_rad": np.stack((t.arm.ik.low, t.arm.ik.high), axis=-1).round(5).tolist(),
    }
    if interface == "joints":
        spec["mode"] = (
            "JOINTS ONLY. Send explicit numeric vectors. No skill execution is available."
        )
        spec.update(joint_options(t))
    if interface == "servo":
        spec["mode"] = "Joint servo only. Use numeric vectors. No skill or waypoint lookup."
        # A dropped aperture or duration must never shift the meaning of an entry.
        schema["properties"]["joints"]["items"].update(minItems=9, maxItems=9)
        spec.update(servo_observation(t))
    if feedback:
        spec["prior_attempt"] = (
            [{"actions": entry["actions"], "outcome": entry["outcome"]} for entry in feedback]
            if camera_only
            else feedback
        )
        if names:
            spec["motor_paths_mm_and_ms"] = {k: t.design.skills[k] for k in names}
    role = """Control a simulated Franka Panda. Use only this observation and image, no tools.
Axes in mm: X right, Y toward the rear, Z up. Object xyz lists are centres.
Return a JSON object with skills and joints arrays. Use one array and leave the other empty.
Skills invoke named Cartesian strokes converted to joint drives by IK. For direct control,
each joints entry contains 7 absolute joint angles (rad), gripper aperture (0-79 mm)
and duration (100-5000 ms). In joints-only mode use direct control exclusively.
A stroke costs one action. Stay within the remaining budget. You can send several strokes
if predictable. After an uncertain operation, especially a probe or a test slide, end
the batch to observe measured effects. On a joints-only setup, the unranked waypoint_library provides absolute candidate motor vectors for all operations. Select and transmit each desired numeric vector. The gripper closes along world X. Return both arrays empty to stop."""
    if interface == "servo":
        role = (
            role.split("On a joints-only setup")[0]
            + """No skill names can be executed in this mode.
You must issue absolute joint commands yourself. The six world-frame Jacobian rows
map small joint changes to dx,dy,dz in mm and angular displacement in radians.
Gripper opening and duration are the final two entries of each nine-number vector.
Repeat the jaw aperture on every vector even when unchanged. Initially the jaws close along X.
pad_history gives [left, right] readings after each command.
normal_n and downward_n are the final 100 ms means in newtons. A positive downward reading
means a load pulls down on the pad. normal_impulse_ns integrates the normal force over the
entire command including settling. Return empty arrays to stop."""
        )
    if named_joints:
        if interface != "servo":
            raise ValueError("Named joints require the servo interface")
        role = named.ROLE
        schema = named.schema(t)
        spec["mode"] = "Direct joint servo. Use all nine named fields on every command."
        for item in spec["history"]:
            item["action"] = named.encode(t, item["action"])
    if interface == "joints" and t.design.template_hint:
        role += " " + t.design.template_hint
    if interface == "joints" and t.pads is not None:
        role += (
            " pad_history reports [left, right] finger forces after every command. "
            "Positive downward_n means a downward pull. It and normal_n are final "
            "100 ms means in newtons. normal_impulse_ns covers the whole command "
            "including settling. When upright, the left finger is on the negative X side."
        )
    if t.pads is not None and t.pads.data is not None:
        spec = ballast_bridge.sensor_readings(spec, precision=t.design.precision_load_cell)
        role += (
            " moment_y_nm is the signed moment of pad contact forces on the hand "
            "about the fingertip midpoint, world +Y axis, in N m over the same 100 ms. "
        )
        if t.design.precision_load_cell:
            role += "Resolution is 0.1 N in compression, 0.02 N downward and 0.0002 N m in pitch."
        else:
            role += "Pad forces are rounded to 0.1 N and moments to 0.001 N m."
    if camera_only:
        role += " Estimate object motion visually. Numeric object telemetry is withheld."
    if t.design.sensor_profile in ("key-encoders-v1", "key-transient-v1"):
        spec = key_enclosure.readings(t, spec)
        role += (
            " Tool feedback uses 0.0001 rad joint encoders. Aperture resolution is 0.1 mm."
            " Finger forces are rounded to 0.01 N and impulses to 0.001 N s."
        )
        if t.design.sensor_profile == "key-transient-v1":
            role += (
                " transient_downward_n records the pair of downward forces over the 10 ms"
                " window with the largest difference during that command. [0,0] means the"
                " difference stayed below 0.5 N. Any disturbance can trigger it."
            )
    return role, json.dumps(spec, allow_nan=False), schema


def decide(
    t,
    model,
    history,
    images,
    interface,
    feedback,
    base_url,
    *,
    camera_only=False,
    previous_view_step=None,
    frozen_step=None,
    exposure_clock=None,
    motion_pair=False,
    named_joints=False,
):
    role, prompt, schema = decision_request(
        t, history, interface, feedback, camera_only=camera_only, named_joints=named_joints
    )
    if motion_pair:
        role += " Images 1 and 2 show the current oblique and side views."
        role += (
            f" Image 3 shows the same side camera {INTERVAL_MS} ms earlier."
            if len(images) == 3
            else " Subsequent observations include an earlier side image."
        )
    if exposure_clock is not None:
        elapsed = exposure_clock["elapsed_ms"]
        times = exposure_clock["captured_ms"]
        role += f" Time since camera trigger is {elapsed} ms. Robot sensors are current."
        role += (
            f" Images 1–3 were taken {times[-1]} ms after trigger."
            if times
            else " Images 1–3 show the last view before trigger."
        )
        if previous_view_step is not None:
            role += (
                f" Images 4–5 show the side and front at {times[-2]} ms."
                if len(times) == 2
                else " Images 4–5 are earlier pre-trigger views."
            )
    elif previous_view_step is not None:
        age = "current" if frozen_step is None else f"from after {frozen_step} commands"
        origin = "your previous decision" if frozen_step is None else "the earlier observation"
        role += (
            f" Images 1–3 are {age}. Images 4 and 5 repeat the right and front views "
            f"from {origin} after {previous_view_step} commands."
        )
    if frozen_step is not None and exposure_clock is None:
        role += (
            f" Cameras are frozen. No image was captured after command {frozen_step}."
            " Use your command history to account for elapsed time. Proprioception is current."
        )
    start = monotonic()
    answer, actual = agents.ask(model, role, prompt, schema, images, base_url=base_url)
    event = {"model": actual, "seconds": round(monotonic() - start, 3), "response": answer}
    if named_joints:
        event["action_index"] = t.used
        answer = named.vectors(t, answer)
    return validate_reply(t, interface, answer), event


def validate_reply(t, interface, answer):
    remaining = t.budget - t.used
    names = sorted(t.design.skills) if interface == "hybrid" else []
    if type(answer) != dict or set(answer) != {"skills", "joints"}:
        return None
    skills, joints = answer["skills"], answer["joints"]
    if not isinstance(skills, list) or not isinstance(joints, list) or (skills and joints):
        return None
    if len(skills or joints) > remaining or any(k not in names for k in skills):
        return None
    for target in joints:
        if (
            not isinstance(target, list)
            or len(target) != 9
            or not all(type(v) is int or (type(v) is float and np.isfinite(v)) for v in target)
            or not 0 <= target[-2] <= 79
            or not 100 <= target[-1] <= 5000
            or np.any(target[:7] < t.arm.ik.low)
            or np.any(target[:7] > t.arm.ik.high)
        ):
            return None
    return list(skills or joints)


def completion_prompt(prompt, completion):
    if completion == "withdraw-165mm":
        return prompt + (
            " After the final release, withdraw the tool tip to Z at least 165 mm. "
            "The assembled objects must remain stable while the hand is clear."
        )
    if completion == "withdraw-80mm":
        return prompt + " Finish by withdrawing the tool tip to Z at least 80 mm."
    return prompt


def run(
    slug,
    seed,
    level,
    *,
    model="reference",
    rgb=True,
    renderer="mujoco",
    pad_monitor=None,
    camera_only=False,
    calls=3,
    folder=None,
    dt=0.002,
    interface="hybrid",
    feedback=None,
    base_url=None,
    viewer=None,
    actions=None,
    on_frame=None,
    on_step=None,
    blueprint=None,
    inspection=False,
    policy=None,
    replay_integration_ms=None,
    replay_completion=None,
    continue_from=None,
    start_grasped=False,
    motion_pair=False,
    camera_noise=None,
    fitted_pads=False,
    domino_profile=None,
    palm_profile=None,
    joint_profile=None,
    named_joints=False,
    replay_calls=None,
):
    if type(named_joints) is not bool or (
        named_joints and (interface != "servo" or policy is not None or model == "reference")
    ):
        raise ValueError("Named joints require a servo model")
    if replay_calls is not None and (
        not named_joints or actions is None or not isinstance(replay_calls, list)
    ):
        raise ValueError("Expected recorded model calls with named joint commands")
    if type(fitted_pads) is not bool or (fitted_pads and slug != "reversing-rail"):
        raise ValueError("Fitted Panda pads require Reversing Rail")
    if palm_profile is not None:
        palm.validate(palm_profile, slug, seed)
    if domino_profile is not None:
        domino.validate(domino_profile, slug)
        if inspection and (not rgb or model == "reference"):
            raise ValueError("Domino Fork inspection requires a policy receiving RGB")
    if camera_noise is not None:
        if slug not in DOCK_TASKS or model == "reference":
            raise ValueError("Camera noise requires a Pendulum Dock or Reversing Rail policy")
        dock_sensor.validate(camera_noise)
    if motion_pair and (slug not in DOCK_TASKS or model == "reference"):
        raise ValueError("Paired side exposures require a Pendulum Dock or Reversing Rail policy")
    if policy is not None and (model == "reference" or actions is not None):
        raise ValueError("Provide a custom model label and no replay actions with a policy")
    if slug == "bayonet" and interface != "servo":
        raise ValueError("Bayonet requires --interface servo --camera-only")
    if slug == "flywheel" and interface != "servo":
        raise ValueError("Flywheel requires --interface servo --camera-only")
    if slug == "scale-transfer" and interface != "servo":
        raise ValueError("Scale Transfer requires --interface servo --camera-only")
    if (
        slug in SERVO_TASKS
        and model != "reference"
        and (interface != "servo" or not rgb or (actions is None and not camera_only))
    ):
        raise ValueError("These agents require --interface servo --camera-only")
    if renderer == "cycles-window" and slug not in DOCK_TASKS:
        raise ValueError("Window lighting requires Pendulum Dock or Reversing Rail")
    ledge = renderer in GUIDE_VIEWS and slug == "bayonet"
    if renderer == "cycles-molded" and not ledge:
        raise ValueError("Molded hardware requires Bayonet")
    if ledge and seed < 128:
        raise ValueError("Enclosed Bayonet guides require seeds from 128")
    if renderer in ("cycles-lens", "cycles-machined") and slug != "reversing-rail" and not ledge:
        raise ValueError("The fixed lens requires Reversing Rail or Bayonet")
    if renderer not in (
        "mujoco",
        *CYCLES,
        *KEEPER_CAMERAS,
    ):
        raise ValueError("Unknown camera renderer")
    if pad_monitor is not None or renderer in KEEPER_CAMERAS:
        from .keeper import covered

        if (
            slug != "spring-latch"
            or not covered(seed, level)
            or model == "reference"
            or interface != "servo"
            or pad_monitor not in (None, "report", "guard", "force")
        ):
            raise ValueError("Use a covered Spring Latch servo policy for the selected sensor")
    if camera_only and not rgb:
        raise ValueError("Camera-only evaluation requires RGB")
    design = build(slug, seed, level, blueprint)
    if domino_profile is not None:
        domino.configure(design)
        if inspection:
            design.prompt += (
                " The three simultaneous images show the board from above, the side and the front."
                " In the front view, X points right and Z points up."
            )
    design.fitted_pads = fitted_pads
    design.palm_profile = palm_profile
    if joint_profile is not None:
        if joint_profile != RATED:
            raise ValueError("Unknown Panda joint profile")
        # Untagged Flywheel records from seed 24 onward already use this
        # drive. Never force them back to the original interpolation clock.
        if not design.rate_limited:
            design.rate_limited = True
            design.prompt += (
                " Fast paths are stretched in time. The episode ends if measured speed exceeds "
                "2.175 rad/s for joints 1–4, 2.61 rad/s for 5–7 or 0.2 m/s per finger."
            )
    if slug == "spring-latch":
        from .keeper import covered

        if covered(seed, level):
            if model == "reference":
                if interface == "servo":
                    raise ValueError(
                        "The reference uses IK. Select joints or supply a servo policy."
                    )
                interface = "joints"
            elif interface != "servo" or (actions is None and not camera_only):
                raise ValueError("Covered Spring Latch requires --interface servo --camera-only")
    if start_grasped:
        from .moving_catch import GRASP, check_grasp

        if slug != "moving-catch" or interface != "servo" or model == "reference":
            raise ValueError("A grasped start requires a Moving Catch servo actor")
        if actions is None and not camera_only:
            raise ValueError("Use --camera-only for a grasped start")
        pickup = [list(a) for a in GRASP]
        if actions is not None and list(actions[: len(pickup)]) != pickup:
            raise ValueError("Recorded grasp differs from the fixed pickup")
        design.prompt += (
            " The first three commands have already placed the hand and closed the fingers"
            " around the stop. The carriage is stationary. You control the lift and all later motion."
        )
    if (design.reference_skills is not None or slug in BRIDGES) and interface == "hybrid":
        interface = "joints"
    completion = "release" if interface == "hybrid" else "withdraw-80mm"
    if interface != "hybrid" and (
        slug in assembly.TASKS
        or slug in ("design", "offset-socket", "keyhole-track", "moving-catch", *SERVO_TASKS)
        or slug in MOMENT_TASKS
    ):
        completion = "withdraw-165mm"
    if slug in ("bayonet", "flywheel"):
        completion = "withdraw-180mm"
    if slug == "scale-transfer":
        completion = "withdraw-340mm"
    # The two original Bayonet pilots included a redundant 165 mm footer.
    # Lock independently enforces the full 180 mm even in those replays.
    if (
        slug == "bayonet"
        and seed in (0, 1)
        and replay_completion == "withdraw-165mm"
        and actions is not None
    ):
        completion = replay_completion
    if replay_completion is not None:
        if actions is None or replay_completion not in ("release", completion):
            raise ValueError("Invalid recorded completion rule")
        if (
            slug
            in ("offset-socket", "inertial-trim", "keyhole-track", "moving-catch", *SERVO_TASKS)
            and replay_completion != completion
        ):
            raise ValueError("This task requires withdrawal after release")
        completion = replay_completion
    clearance = {
        "release": 0.0,
        "withdraw-165mm": 0.165,
        "withdraw-180mm": 0.180,
        "withdraw-340mm": 0.340,
        "withdraw-80mm": 0.08,
    }[completion]
    design.prompt = completion_prompt(design.prompt, completion)
    if replay_integration_ms is not None:
        if actions is None:
            raise ValueError("A recorded time step requires a recorded trajectory")
        # Preserve earlier brake and rail recordings at their measured resolution.
        if (
            slug in ("blind-brake", "inertial-trim")
            and design.substeps == 8
            and replay_integration_ms == dt * 1000 / 4
        ):
            design.substeps = 4
        # Early insertion and sliding trials used a single integration step.
        if (
            slug == "twin-pin" or slug in pucks.FINE_CONTACT
        ) and replay_integration_ms == dt * 1000:
            design.substeps = 1
        if replay_integration_ms != dt * 1000 / design.substeps:
            raise ValueError("Unknown integration step in replay")
    if interface not in ("hybrid", "joints", "servo") or calls < 1:
        raise ValueError("Expected hybrid, joints or servo and a positive call budget")
    with closing(Trial(design, dt=dt)) as t:
        if renderer in PAIRED_CAMERAS:
            t.design.prompt += (
                " The two simultaneous images are an oblique view from above and a low front view."
                " World X points right in both. The front view shows height along Z."
            )
        if pad_monitor is not None:
            from .keeper import PadMonitor

            t.pads = t.pad_monitor = PadMonitor(t, pad_monitor)
            t.design.prompt += t.pad_monitor.description()
        elif design.sensor_profile == "flywheel-twist-v1":
            from .flywheel import TwistPads, zero_offset

            t.pads = TwistPads(t, zero_offset(seed))
        elif design.sensor_profile == "key-transient-v1":
            t.pads = TransientPads(t.model, t.dt)
        elif (
            interface == "servo"
            or slug in MOMENT_TASKS
            or slug in ("offset-socket", "keyhole-track", "moving-catch")
        ):
            has_moment = slug in MOMENT_TASKS or (slug == "scale-transfer" and seed >= 48)
            t.pads = PadFeedback(t.model, t.dt, moment_data=t.data if has_moment else None)
        if interface == "servo" and model == "reference" and actions is None:
            raise ValueError("The reference uses IK. Select joints or supply a servo policy.")
        if interface != "hybrid":
            t.budget *= max(map(len, design.skills.values()), default=1)
            if model == "reference" and actions is None:
                library = joint_library(t, privileged=True)
                actions = [v for key in design.reference for v in library[key]]
            if actions is not None and any(not isinstance(a, list) for a in actions):
                raise ValueError("Joint track requires explicit numeric joint vectors")
        if viewer:
            viewer.begin(slug, 1, t)
        t.on_frame = viewer.frame if viewer else on_frame
        t.on_step = on_step
        rail = None
        passage = None
        ride = None
        journey = None
        exposures = None
        lock = None
        coast = None
        transfer = None
        if slug == "scale-transfer":
            from .scale_transfer import Transfer

            t.on_step = transfer = Transfer(t, on_step)
        if slug == "flywheel":
            from .flywheel import Coast

            t.on_step = coast = Coast(t, on_step)
        if slug == "bayonet":
            from .bayonet_load import condition
            from .bayonet_trace import Lock

            variant = condition(seed)
            t.on_step = lock = Lock(
                t, on_step, fragile=variant == "fragile", guide_limit=variant == "guide-limit"
            )
        if slug in DOCK_TASKS:
            if slug == "reversing-rail":
                from .reversing_rail import Journey
            else:
                from .pendulum_dock import Journey

            if motion_pair and actions is None:
                exposures = DockExposure(t)

            def sample(trial):
                exposures.sample(trial)
                if on_step:
                    on_step(trial)

            t.on_step = journey = Journey(t, level, sample if exposures else on_step)
        if slug == "moving-catch":
            from .moving_catch import Ride

            t.on_step = ride = Ride(t, level, on_step)
            if ride.chute >= 0 and model != "reference" and actions is None and not camera_only:
                raise ValueError("Timed chute trials require --camera-only to hide carriage state")
        if slug == "keyhole-track":
            from .keyhole_track import Passage, enclosed

            if enclosed(seed) and model != "reference" and actions is None and not camera_only:
                raise ValueError("Enclosed key trials require --camera-only to hide key pose")
            t.on_step = passage = Passage(t, seed, level, on_step)
        if slug == "inertial-trim":
            from .inertial_trim import LEVEL_TRANSPORT_START, RailTrace

            t.on_step = rail = RailTrace(t, on_step, level_transport=seed >= LEVEL_TRANSPORT_START)
        if on_frame:
            on_frame(t)
        if t.error or t.success():
            raise ValueError(f"{slug} has an invalid or solved initial state")
        record = {
            "protocol": "lab-v1",
            "completion": completion,
            "inspection": inspection,
            "blueprint": blueprint,
            "max_calls": calls,
            "feedback": feedback,
            "task": slug,
            "seed": seed,
            "level": level,
            "scene": t.scene_hash,
            "model": model,
            "interface": interface,
            **({"joint_profile": joint_profile} if joint_profile else {}),
            **({"named_joints": True} if named_joints else {}),
            "rgb": bool(rgb and model != "reference"),
            "renderer": renderer,
            **({"pad_monitor": pad_monitor} if pad_monitor else {}),
            **({"motion_pair": True} if motion_pair else {}),
            **({"fitted_pads": True} if fitted_pads else {}),
            **({"palm_profile": palm_profile} if palm_profile else {}),
            **({"domino_profile": domino_profile} if domino_profile else {}),
            **({"camera_noise": camera_noise} if camera_noise is not None else {}),
            "camera_only": camera_only,
            "step_ms": dt * 1000,
            "integration_ms": t.dt * 1000,
            "prompt": design.prompt,
            "initial": sense(t),
            "calls": [],
            "trajectory": [],
        }
        if slug in MOMENT_TASKS:
            record["sensor_profile"] = (
                "bridge-precision-v1" if design.precision_load_cell else "bridge-rounded-v1"
            )
        if design.sensor_profile:
            record["sensor_profile"] = design.sensor_profile
        pending = list(
            actions if actions is not None else design.reference if model == "reference" else []
        )
        if start_grasped:
            record["setup_steps"] = len(pickup)
            if actions is None:
                pending = pickup.copy()
        if replay_calls is not None:
            # Reconstruct each decision from its raw named fields. The trajectory
            # supplied to replay is used only for the independent comparison.
            pending = pickup.copy() if start_grasped else []
        if continue_from is not None:
            previous = continue_from
            fields = (
                "task",
                "seed",
                "level",
                "scene",
                "interface",
                "joint_profile",
                "palm_profile",
                "domino_profile",
                "named_joints",
                "step_ms",
                "integration_ms",
                "model",
                "renderer",
                "rgb",
                "camera_only",
                "initial",
                "prompt",
                "sensor_profile",
            )
            if (
                actions is not None
                or policy is not None
                or model == "reference"
                or previous["reason"] != "call_limit"
                or slug not in BRIDGES
                or interface != "servo"
                or previous["max_calls"] != len(previous["calls"])
                or calls <= previous["max_calls"]
                or any(previous.get(k) != record.get(k) for k in fields)
            ):
                raise ValueError("Incompatible continuation or no extra calls")
            pending = [row["action"] for row in previous["trajectory"]]
            decisions = [
                named.vectors(t, c["response"]) if named_joints else c["response"]
                for c in previous["calls"]
            ]
            if None in decisions or pending != [
                v for decision in decisions for v in decision["joints"]
            ]:
                raise ValueError("Continued commands differ from original decisions")
            record["calls"] = list(previous["calls"])
            record["continued_after_calls"] = len(record["calls"])
            record["continued_after_actions"] = len(pending)
        reason = "budget"

        def complete():
            if coast is not None and not coast.released:
                return False
            if lock is not None and not lock.seated:
                return False
            if journey is not None and not (journey.grasp and journey.route_clear):
                return False
            if slug == "reversing-rail" and journey.crossing and not journey.crossing.crossed:
                return False
            if ride is not None and ride.landing is None:
                return False
            if passage is not None and len(passage.crossings) != 2:
                return False
            return t.success() and (not clearance or t.arm.tip(t.data)[2] >= clearance)

        previous_views = None
        last_exposure = None
        captured_ms = []
        for step in range(t.budget):
            if not pending and replay_calls is not None:
                index = len(record["calls"])
                if index >= calls:
                    reason = "call_limit"
                    break
                if index >= len(replay_calls) or not isinstance(replay_calls[index], dict):
                    raise ValueError("Missing named joint decision")
                event = replay_calls[index]
                if (
                    type(event.get("action_index")) is not int
                    or event["action_index"] != t.used
                    or "response" not in event
                ):
                    raise ValueError("Missing or misplaced named joint decision")
                record["calls"].append(event)
                pending = validate_reply(t, interface, named.vectors(t, event["response"]))
                if not pending:
                    reason = "invalid_action" if pending is None else "stop"
                    break
            if not pending:
                if continue_from is not None:
                    if (
                        record["trajectory"] != continue_from["trajectory"]
                        or t.pads.history != continue_from["pad_history"]
                        or telemetry(t) != continue_from["physics"]
                    ):
                        raise ValueError("Unable to reproduce the original call boundary")
                    continue_from = None
                if actions is not None or model == "reference":
                    reason = "plan_ended"
                    break
                if len(record["calls"]) >= calls:
                    reason = "call_limit"
                    break
                if renderer in PAIRED_CAMERAS:
                    views = ["top", "side"]
                elif domino_profile and inspection:
                    views = ["top", "side", "detail"]
                elif design.cameras and not domino_profile:
                    views = list(design.cameras)
                else:
                    views = ["top"] if policy is not None else ["top", "side"]
                    if inspection and policy is None:
                        views.append("detail")
                frozen_step = None
                exposure_clock = None
                # Preserve all pixels including shadows and reflections between
                # exposures. A batch can cross both hardware trigger times.
                sources = [t]
                if ride is not None and ride.trigger is not None and design.exposure_times:
                    sources = ride.frames[len(captured_ms) :]
                    captured_ms.extend(
                        round((f.ticks - ride.trigger) * t.dt * 1000, 3) for f in sources
                    )
                    exposure_clock = {
                        "elapsed_ms": round((t.ticks - ride.trigger) * t.dt * 1000, 3),
                        "captured_ms": captured_ms.copy(),
                    }
                elif ride is not None and ride.shutter_closed:
                    sources = []
                for source in sources:
                    images = []
                    if rgb and renderer in PAIRED_CAMERAS:
                        if renderer == "benchpair":
                            from .keeper_benchpair import render
                        else:
                            from .keeper_stereo import render

                        images = render(source, views)
                        if len(images) != 2:
                            raise ValueError("Expected two simultaneous camera images")
                    elif rgb and renderer == "workshop":
                        from .keeper_camera import render

                        images = render(source, views)
                    elif rgb and renderer in CYCLES:
                        from .cameras import cycles

                        lighting = {}
                        if ledge:
                            lighting["guide"] = renderer
                        elif renderer != "cycles":
                            lighting["window"] = True
                            if renderer in ("cycles-lens", "cycles-machined"):
                                lighting["lens"] = True
                            if renderer == "cycles-machined":
                                lighting["machined"] = True
                        images = cycles(source, views, **lighting)
                    elif rgb:
                        images = [picture(source, view) for view in views]
                    if exposures is not None and step:
                        earlier = exposures.earlier(t, "cycles" if renderer in CYCLES else renderer)
                        if earlier is None:
                            raise ValueError("Missing the earlier side exposure")
                        if renderer in CYCLES:
                            images.extend(cycles(earlier, ["side"], **lighting))
                        else:
                            images.append(picture(earlier, "side"))
                        views.append("side_earlier")
                    if camera_noise is not None:
                        # Use acquisition time and camera identity, never the physical
                        # seed, so the two loads cannot be identified by reset noise.
                        images = [
                            dock_sensor.expose(
                                image,
                                camera_noise,
                                earlier.ticks if view == "side_earlier" else source.ticks,
                                "side" if view == "side_earlier" else view,
                            )
                            for image, view in zip(images, views, strict=True)
                        ]
                    previous_step = None
                    if images and design.remember_inspection and policy is None:
                        current = (source.used, images[1:])
                        if previous_views is not None:
                            previous_step, pair = previous_views
                            images.extend(pair)
                        previous_views = current
                    last_exposure = (source.used, images, previous_step)
                camera_step, images, previous_step = last_exposure
                if not sources or sources[-1].ticks < t.ticks:
                    frozen_step = camera_step
                if images and folder:
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    for idx, view in enumerate(images):
                        (Path(folder) / f"observation-{step}-{idx}.png").write_bytes(view)

                def request(
                    images=images,
                    views=views,
                    previous_step=previous_step,
                    frozen_step=frozen_step,
                    camera_step=camera_step,
                    exposure_clock=exposure_clock,
                ):
                    if policy is not None:
                        observation = {
                            "task": slug,
                            "prompt": design.prompt,
                            **_public_state(sense(t), camera_only),
                            "skills": sorted(design.skills) if interface == "hybrid" else [],
                        }
                        if interface == "joints":
                            observation.update(joint_options(t))
                        if ride is not None and ride.chute >= 0:
                            observation["camera_step"] = camera_step
                            observation["camera_frozen"] = frozen_step is not None
                            if exposure_clock is not None:
                                observation["exposure_clock"] = {
                                    **exposure_clock,
                                    "captured_ms": exposure_clock["captured_ms"].copy(),
                                }
                        if interface == "servo":
                            observation.update(servo_observation(t))
                        if motion_pair and len(images) == 3:
                            observation["side_history_ms"] = INTERVAL_MS
                        if design.sensor_profile in ("key-encoders-v1", "key-transient-v1"):
                            observation = key_enclosure.readings(t, observation)
                        if t.pads is not None and t.pads.data is not None:
                            observation = ballast_bridge.sensor_readings(
                                observation, precision=design.precision_load_cell
                            )
                        for view, image in zip(views, images):
                            field = "rgb" if view == "top" else f"rgb_{view}"
                            observation[field] = np.asarray(Image.open(io.BytesIO(image)))
                        action = policy.act(observation)
                        if isinstance(action, np.ndarray):
                            action = action.tolist()
                        if interface != "hybrid" and isinstance(action, str) and action != "stop":
                            raise ValueError("No skill shortcuts on joints track")
                        return ([] if action == "stop" else [action]), {
                            "model": model,
                            "response": action,
                        }
                    return decide(
                        t,
                        model,
                        record["trajectory"],
                        images,
                        interface,
                        feedback,
                        base_url,
                        camera_only=camera_only,
                        previous_view_step=previous_step,
                        motion_pair=motion_pair,
                        named_joints=named_joints,
                        frozen_step=frozen_step,
                        exposure_clock=exposure_clock,
                    )

                if viewer:
                    from concurrent.futures import ThreadPoolExecutor, wait

                    with ThreadPoolExecutor(1) as pool:
                        future = pool.submit(request)
                        while not wait([future], timeout=0.06).done:
                            viewer.waiting()
                        pending, event = future.result()
                else:
                    pending, event = request()
                if domino_profile:
                    event["action_index"] = step
                if images:
                    event["image_sha256"] = [sha256(view).hexdigest() for view in images]
                if motion_pair and step:
                    event["side_history_ms"] = INTERVAL_MS
                if previous_step is not None:
                    event["previous_view_step"] = previous_step
                if frozen_step is not None:
                    event["frozen_step"] = frozen_step
                if exposure_clock is not None:
                    event["exposure_clock"] = exposure_clock
                record["calls"].append(event)
                if not pending:
                    reason = "invalid_action" if pending is None else "stop"
                    break
            action = pending.pop(0)
            if (
                any(x is not None for x in (journey, lock, coast, transfer))
                and validate_reply(t, interface, {"skills": [], "joints": [action]}) is None
            ):
                if actions is not None:
                    title = slug.replace("-", " ").title()
                    raise ValueError(f"Invalid {title} joint recording")
                reason = "invalid_action"
                break
            if viewer:
                viewer.action(step + 1, action)
            t.act(action)
            if (
                t.pad_monitor is not None
                and t.pad_monitor.interruption
                and (actions is None or replay_calls is not None)
            ):
                # Discard the rest of the model batch, including during
                # replay from the original named fields.
                pending.clear()
            if start_grasped and t.used == len(pickup):
                check_grasp(t)
            if rail is not None:
                rail.sample(t)
            if ride is not None:
                ride.sample()
            cleared = coast is not None and coast.wait_for_rest(t, clearance)
            if transfer is not None:
                transfer.wait_for_rest(t)
            record["trajectory"].append({"action": action, "after": sense(t)})
            if t.error:
                reason = t.error
                break
            if transfer is not None:
                if transfer.balanced:
                    reason = "success"
                    break
                continue
            committed = slug == "reversing-rail" and journey.committed(t)
            if complete():
                # Require the success predicate to hold continuously for 250 ms.
                sustained = True
                for _ in range(round(0.25 / t.dt)):
                    t._step()
                    if not complete():
                        sustained = False
                        break
                if sustained and t.contacts:
                    reason = "success"
                    break
                if t.error:
                    reason = t.error
                    break
            if cleared:
                reason = "missed_index"
                break
            # A cleared release on either side ends a Reversing Rail attempt.
            # Otherwise a blind batch could try both signs in the same episode.
            if committed:
                reason = "missed_delivery" if journey.route_clear else "missed_index"
                break
        if replay_calls is not None and len(record["calls"]) != len(replay_calls):
            raise ValueError("Extra named joint decisions after termination")
        record.update(
            reason=reason, success=reason == "success", final=sense(t), physics=telemetry(t)
        )
        record["normal_impulse_ns"] = round(float(t.normal_impulse), 6)
        if t.pads is not None:
            record["pad_history"] = t.pads.history
        if rail is not None:
            record["rail_trace"] = rail.result(t)
        if passage is not None:
            record["passage"] = passage.result()
        if lock is not None:
            record["lock"] = lock.result()
        if coast is not None:
            record["coast"] = coast.result(t)
        if transfer is not None:
            record["transfer"] = transfer.result()
        if ride is not None:
            record["ride"] = ride.result()
        if journey is not None:
            record["journey"] = journey.result(t)
        if np.any(t.model.jnt_type == mj.mjtJoint.mjJNT_FREE):
            record["support_loads"] = support_loads(t)
        if viewer:
            viewer.end(t, record)
        if folder:
            dump(Path(folder) / "episode.json", record)
        return record
