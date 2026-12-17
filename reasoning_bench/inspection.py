"""URDF discovery and deterministic reach checks using the evaluation controllers."""

from contextlib import closing
from itertools import product

from linked_mazes.layout import H, W
from linked_mazes.scene import pose
from marble_maze.control import LIFT, MAX_LIFT, MAX_TILT

from .protocol import BALANCE, FOUR_MARBLES, TASKS, TRAY_TASKS, make_trial
from .robots import select_robot
from .urdf import describe_tree


def _probes(task, trial):
    if task == BALANCE:
        from balance.control import CLEAR, release_position
        from balance.scene import HOME, LIMIT

        # Cover the table and both ends of the tilt range. The robot can
        # collect a tested cube from either stop or a settled interior pose.
        targets = [(x, y, h, 0.0) for x, y, z in HOME for h in (CLEAR, z)]
        for mm, pitch in product(range(50, 251), (-LIMIT, 0.0, LIMIT)):
            x, y, z = release_position(mm, pitch)
            targets.extend(((x, y, CLEAR, pitch), (x, y, z, pitch)))

        def solve(position):
            return trial.drive.ik.solve_pose(*trial.drive.target_pose(position[:3], position[3]))

        return solve, targets, ("mount",), [trial.drive.ik]
    if task in TRAY_TASKS:
        angles = (-MAX_TILT, 0.0, MAX_TILT)
        targets = [(0, 0, 0), (0.032, 0, 0), *product((0.04, LIFT, MAX_LIFT), angles, angles)]
        return trial.drive.command, targets, ("left_mount", "right_mount"), trial.drive.arms
    targets = [pose(state) for state in product(range(W), range(H), range(H))]
    return trial.drive.solve, targets, ("mount",), [trial.drive]


def inspect_urdf(
    path, *, task=None, base_link=None, ee_link=None, home=None, pairing=None, passive_pitch=False
):
    if not passive_pitch and all(arg is None for arg in (task, ee_link, home, pairing)):
        print(describe_tree(path, base_link))
        print("Select a wrist or tool before the fingers with --ee-link NAME.")
        print(f"Add --task NAME to check reach. Choose from {', '.join(TASKS)}.")
        return 0
    _, arm = select_robot(
        task=task,
        urdf=path,
        base_link=base_link,
        ee_link=ee_link,
        home=home,
        pairing=pairing,
        passive_pitch=passive_pitch,
    )
    if "native" in arm:
        print(f"Manufacturer URDF and meshes   {arm['native']}   {arm['asset_sha256']}")
    print(f"{arm['base_link']} → {arm['ee_link']}   {len(arm['home'])} moving joints per arm")
    moving = (j for j in arm["joints"] if j["type"] != "fixed")
    for i, (joint, value) in enumerate(zip(moving, arm["home"], strict=True), 1):
        unit = "m" if joint["type"] == "prismatic" else "rad"
        print(
            f"{i:2}  {joint['name']}   {value:g} {unit}   [{joint['lower']:g}, {joint['upper']:g}]"
        )
    print("--home=" + ",".join(str(v) for v in arm["home"]))
    if task is None:
        return 0
    spec = TASKS[task]
    layout = spec.cases("smoke", None)[0].layout
    if task in TRAY_TASKS:
        wrist = "passive pitch hinges" if passive_pitch else "rigid wrists"
        print(f"Two arms, {arm.get('pairing', 'mirrored')}, {wrist}")
    with closing(make_trial(spec.default_track, layout, task=task, robot="urdf", arm=arm)) as trial:
        solve, targets, mounts, drives = _probes(task, trial)
        for mount in mounts:
            print(f"{mount} XYZ (m)  " + " ".join(f"{n:.4f}" for n in trial.data.body(mount).xpos))
        # A failed solve can leave the scratch arm against a joint limit.
        # Probe each target independently from the actual initial configuration.
        failures = []
        for target in targets:
            for drive in drives:
                drive.scratch.qpos[drive.axes] = trial.data.qpos[drive.axes]
            if solve(target) is None:
                failures.append(target)
    print(f"{spec.title}   IK reached {len(targets) - len(failures)}/{len(targets)} sample poses.")
    if failures:
        units = "x, y, z, pitch" if task == BALANCE else "x, y, yaw"
        if task in TRAY_TASKS:
            units = "lift, roll, pitch"
        values = ", ".join(f"{v:.6g}" for v in failures[0])
        print(f"First failed target ({units}) = ({values}). Check --home and --ee-link.")
    policy = "precision" if task == FOUR_MARBLES else "oracle"
    print(
        f"This checks kinematics only. Use run --task {task} --policy {policy} to test the physics."
    )
    return int(bool(failures))
