"""Export a recorded benchmark episode to a mesh and motion file for Blender."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np

from reasoning_bench.protocol import BLIND, apply, finish, make_trial
from reasoning_bench.report import read_run
from reasoning_bench.robots import canonical, episode_identity


def geometry(model):
    items = []
    for i in range(model.ngeom):
        g = model.geom(i)
        mat = int(model.geom_matid[i])
        kind = mj.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        item = {
            "name": g.name or f"{model.body(model.geom_bodyid[i]).name}_{i}",
            "kind": kind,
            "body": model.body(model.geom_bodyid[i]).name,
            "size": g.size.tolist(),
            "material": model.material(mat).name if mat >= 0 else "",
            "rgba": (model.mat_rgba[mat] if mat >= 0 else g.rgba).tolist(),
            "mesh": None,
        }
        if kind == "mesh":
            idx = model.geom_dataid[i]
            v, f = model.mesh_vertadr[idx], model.mesh_faceadr[idx]
            item.update(
                mesh=model.mesh(idx).name,
                vertices=model.mesh_vert[v : v + model.mesh_vertnum[idx]].tolist(),
                faces=model.mesh_face[f : f + model.mesh_facenum[idx]].tolist(),
            )
        items.append(item)
    return items


def export(folder, case_id, out):
    manifest, rows, cases = read_run(folder)
    task = manifest["task"]
    if case_id is not None and case_id not in manifest["case_ids"]:
        raise ValueError("Unknown case. See run.json for the case IDs")
    index = manifest["case_ids"].index(case_id) if case_id is not None else 0
    case, row = cases[index], rows[index]
    frames = []
    active_keys = []

    def frame(trial):
        d = trial.data
        if task == BLIND:
            contacts = set(d.contact.geom.flatten())
            active_keys.append(next((i for i, g in enumerate(trial.keys) if g in contacts), None))
        transforms = np.empty((trial.model.ngeom, 7))
        transforms[:, :3] = d.geom_xpos
        for quat, mat in zip(transforms[:, 3:], d.geom_xmat):
            mj.mju_mat2Quat(quat, mat)
        frames.append(transforms.tolist())

    track = manifest["track"]
    with closing(
        make_trial(
            track,
            case.layout,
            frame,
            task=task,
            robot=manifest.get("robot", "carriage"),
            arm=manifest.get("arm"),
            occlusion=manifest.get("occlusion", "none"),
            sensors=manifest.get("sensors", "none"),
        )
    ) as trial:
        frame(trial)
        for action in row["actions"]:
            if trial.done:
                raise ValueError(f"Extra actions after termination of {case.id}")
            apply(trial, track, action, task=task)
        if round(trial.data.time * 1000) % 40:
            frame(trial)
        if not trial.done and row["reason"] == "invalid_action":
            trial.reason = "invalid_action"
        measured = finish(case, trial, track, row["actions"], task=task)
        if "robot" in manifest:
            measured.update(episode_identity(manifest))
        if measured["scene_sha256"] != row["scene_sha256"]:
            raise ValueError("Scene changed. Use the original benchmark revision to export.")
        if canonical(measured) != canonical(row):
            raise ValueError("The recorded physics did not replay exactly")
        with out.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "task": task,
                    "objects": geometry(trial.model),
                    "frames": frames,
                    "fps": 25,
                    "active_keys": active_keys,
                },
                stream,
                allow_nan=False,
            )
    print(f"Exported {case.id} with {len(frames)} frames to {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--case")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    export(args.folder, args.case, args.out)
