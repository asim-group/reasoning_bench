"""Run SmolVLA Base on the Linked Mazes bridge or the two-arm Marble Maze tray."""

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

POLICY = "lerobot/smolvla_base"
REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
STATS = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
CHECKSUMS = {
    "smolvla_base/config.json": "650584b56c104720f7a3c91d1ec6bec9e8de8ac11e60c92ba2fa82d93eda147d",
    "smolvla_base/model.safetensors": "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb",
    "smolvla_base/" + STATS: "490ab239d96e263687c0b2e386a0afbc235a2eceb9857c36ed32f2f162a3e7c8",
    "vlm/tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "vlm/config.json": "ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17",
}
URDF = Path(__file__).resolve().parents[2] / "reasoning_bench/assets/so101/so101.urdf"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SIDES = ("left", "right")
WIDOWX_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


def verify(root):
    for name, expected in CHECKSUMS.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checkpoint file {name}")


def fetch(root):
    from huggingface_hub import snapshot_download

    snapshot_download(
        POLICY,
        revision=REVISION,
        local_dir=root / "smolvla_base",
        allow_patterns=["config.json", "model.safetensors", STATS],
        token=False,
    )
    snapshot_download(
        BACKBONE,
        revision=BACKBONE_REV,
        local_dir=root / "vlm",
        allow_patterns=["*.json", "merges.txt"],
        token=False,
    )
    verify(root)


def bare_arm(path):
    """Keep the URDF link frames for FK without loading visual or collision meshes."""
    robot = ET.parse(path).getroot()
    for link in robot.findall("link"):
        for geom in link.findall("visual") + link.findall("collision"):
            link.remove(geom)
    options = ET.SubElement(robot, "mujoco")
    ET.SubElement(options, "compiler", fusestatic="false")
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


class BridgeProjector:
    """Project single-arm targets onto the planar guide using the bare arm only."""

    def __init__(self, obs, *, limit_lead=False):
        names = tuple(obs.get("robot", {}).get("joint_names", ()))
        if obs["task"] != "linked-mazes" or obs["track"] not in ("continuous", "discrete"):
            raise ValueError("Use --task linked-mazes --rgb")
        if limit_lead and obs["track"] != "continuous":
            raise ValueError("--limit-lead requires --track continuous")
        # Match the flange-to-tool offsets from native.chain at the default mounts.
        if names == WIDOWX_JOINTS:
            path = URDF.parents[1] / "wx250s/wx250s.urdf"
            self.tip = "wx250s/ee_arm_link"
            self.offset = [-0.045425, 0, 0]
            self.axes = [0, 1, 2, 4, 5]
            # Pan and wrist rotation have opposite axes in the two URDFs.
            self.signs = np.array([-1, 1, 1, 1, -1])
        elif names == JOINTS:
            path = URDF
            self.tip = "gripper_link"
            self.offset = [0.00360060695, 0, 0]
            self.axes = list(range(5))
            self.signs = np.ones(5)
        else:
            raise ValueError("Linked Mazes needs --robot wx250s or --robot so101")
        self.model = bare_arm(path)
        self.data = mj.MjData(self.model)
        self.indices = [self.model.joint(key).qposadr[0] for key in names]
        self.limits = np.stack([self.model.joint(key).range for key in names]).T
        self.start = np.asarray(obs["robot"]["qpos"], dtype=float)
        self.origin = np.asarray(obs["proprio"][:3], dtype=float)
        self.requested = self.origin.copy() if limit_lead else None
        self.xy0, self.rot0 = self._pose(self.start)

    def _pose(self, angles):
        self.data.qpos[self.indices] = np.clip(angles, *self.limits)
        mj.mj_kinematics(self.model, self.data)
        flange = self.data.body(self.tip)
        rotation = flange.xmat.reshape(3, 3).copy()
        return (flange.xpos + rotation @ self.offset)[:2], rotation

    def state(self, obs, mean, std):
        delta = np.asarray(obs["robot"]["qpos"]) - self.start
        state = np.empty((1, 6), np.float32)
        state[0, :5] = self.signs * np.rad2deg(delta[self.axes]) / std[:5]
        state[0, 5] = -mean[5] / std[5]  # The gripper starts attached and stays closed.
        return state

    def target(self, sample, std):
        angles = self.start.copy()
        angles[self.axes] += self.signs * np.deg2rad(sample[:5] * std[:5])
        xy, rotation = self._pose(angles)
        relative = rotation @ self.rot0.T
        yaw = np.arctan2(relative[1, 0], relative[0, 0])
        return self.origin + np.r_[xy - self.xy0, yaw]

    def command(self, target, obs, *, preview=False):
        # Track the projected pose over 0.5 s, subject to the benchmark rate limits.
        error = np.subtract(target, obs["proprio"][:3], dtype=float)
        error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
        rates = np.array([0.08, 0.08, 0.65])
        if self.requested is None:
            return np.clip(error / (0.5 * rates), -1, 1).tolist()
        # Bound how far the requested pose leads the measured tool, including
        # when contact prevents following a command. No force or wall data.
        pose = np.asarray(obs["proprio"][:3])
        lead = np.array([0.00055, 0.00055, 0.003])
        desired = pose + np.clip(error / 10, -lead, lead)
        step = rates / 20
        action = np.clip((desired - self.requested) / step, -1, 1)
        if not preview:
            self.requested += action * step
        return action.tolist()

    @staticmethod
    def move(targets, obs):
        """Quantize the median requested displacement to one of the six grid moves."""
        x, y, yaw = obs["proprio"][:3]
        tx, ty, angles = np.asarray(targets).T
        # The two pins are 120 mm either side of the midpoint.
        swing = 0.120 * (np.sin(angles) - np.sin(yaw))
        delta = np.median([tx - x, ty - y - swing, ty - y + swing], axis=1)
        axis = int(np.argmax(np.abs(delta)))
        if abs(delta[axis]) < 1e-8:
            return "stop"
        return ("><", "UD", "ud")[axis][int(delta[axis] < 0)]


class Projector:
    """Map two joint trajectories to handle heights and their common roll using FK."""

    def __init__(self):
        self.model = bare_arm(URDF)
        self.data = mj.MjData(self.model)
        self.indices = [self.model.joint(key).qposadr[0] for key in JOINTS]
        self.limits = np.stack([self.model.joint(key).range for key in JOINTS]).T

    def wrist(self, angles):
        self.data.qpos[self.indices] = np.clip(angles, *self.limits)
        mj.mj_kinematics(self.model, self.data)
        flange = self.data.body("gripper_link")
        # Fixed bases face the worktop with a -90 degree yaw.
        rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) @ flange.xmat.reshape(3, 3)
        # Native grasp point in the flange frame, 70 mm below the control frame.
        z = flange.xpos[2] + rotation[2] @ [-0.0029, 0, -0.025]
        return z, rotation

    def calibrate(self, obs):
        expected = [side + "_" + key for side in SIDES for key in JOINTS]
        if obs["task"] != "marble-maze" or obs.get("robot", {}).get("joint_names") != expected:
            raise ValueError("Use marble-maze with --robot so101 --passive-pitch --rgb")
        self.start = np.asarray(obs["robot"]["qpos"]).reshape(2, 5)
        self.reference = [self.wrist(q) for q in self.start]
        self.heights = np.array(obs["proprio"][:2])

    def commands(self, angles, openings):
        lifts, rolls = [], []
        for i, target in enumerate(angles):
            height, rot = self.wrist(target)
            z0, initial = self.reference[i]
            relative = rot @ initial.T
            lifts.append((self.heights[i] + height - z0) / 0.045 - 1)
            rolls.append(np.arctan2(-relative[1, 2], relative[2, 2]))
        return np.clip([*(1 - openings / 50), *lifts, np.mean(rolls) / 0.14], -1, 1).tolist()


def tilt_only(action):
    """Keep the requested differential lift and roll, with grips and height fixed."""
    _, _, left, right, roll = action
    center = 0.064 / 0.045 - 1
    half_diff = float(np.clip((right - left) / 2, center - 1, 1 - center))
    return [1.0, 1.0, center - half_diff, center + half_diff, roll]


class Worker:
    def __init__(self, root, device, horizon, seed, assisted=False, limit_lead=False):
        self.assisted = assisted
        self.limit_lead = limit_lead
        verify(root)
        os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        import draccus
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy
        from safetensors.numpy import load_file

        self.torch = torch
        self.device = device
        self.seed = seed
        self.horizon = horizon
        torch.set_num_threads(4)
        folder = root / "smolvla_base"
        config = json.loads((folder / "config.json").read_text())
        if config.pop("type") != "smolvla" or config["vlm_model_name"] != BACKBONE:
            raise ValueError("Unexpected policy configuration")
        # The complete checkpoint already contains all vision and language weights.
        config.update(device="cpu", load_vlm_weights=False, vlm_model_name=str(root / "vlm"))
        cfg = draccus.decode(SmolVLAConfig, config)
        policy = SmolVLAPolicy.from_pretrained(
            folder, config=cfg, local_files_only=True, strict=True
        )
        self.policy = policy.float().to(device).eval()
        self.tokenizer = self.policy.model.vlm_with_expert.processor.tokenizer
        self.tokenizer.padding_side = "right"
        stats = load_file(folder / STATS)
        self.mean = stats["so100.buffer.action.mean"]
        self.std = stats["so100.buffer.action.std"]
        self.fk = None
        self.queue = deque()
        print(
            f"Loaded {POLICY}@{REVISION} on {device}, {sum(p.numel() for p in policy.parameters())} parameters",
            file=sys.stderr,
        )

    def reset(self):
        self.queue.clear()
        self.raised = False
        self.policy.reset()
        self.noise = self.torch.Generator().manual_seed(self.seed)

    def predict(self, obs):
        start = time.monotonic()
        torch = self.torch
        with Image.open(io.BytesIO(base64.b64decode(obs["rgb"]))) as image:
            frame = np.array(image.convert("RGB"))
        prompt = obs["prompt"].strip() + "\n"
        bridge = isinstance(self.fk, BridgeProjector)
        if bridge:
            state = self.fk.state(obs, self.mean, self.std)
            text = [prompt]
        else:
            # Align the measured start posture with the published mean SO-100 action.
            joints = np.asarray(obs["robot"]["qpos"]).reshape(2, 5)
            state = np.empty((2, 6), np.float32)
            state[:, :5] = np.rad2deg(joints - self.fk.start) / self.std[:5]
            state[:, 5] = (100 * np.logical_not(obs["grips"]) - self.mean[5]) / self.std[5]
            text = [f"{side.title()} arm. " + prompt for side in SIDES]
        count = len(text)
        rgb = torch.from_numpy(frame).permute(2, 0, 1).float().div_(255)
        cfg = self.policy.config
        tokens = self.tokenizer(
            text,
            max_length=cfg.tokenizer_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        batch = {
            "observation.images.camera1": rgb.unsqueeze(0).repeat(count, 1, 1, 1),
            "observation.state": torch.from_numpy(state),
            "observation.language.tokens": tokens.input_ids,
            "observation.language.attention_mask": tokens.attention_mask.bool(),
        }
        noise = torch.randn((count, cfg.chunk_size, cfg.max_action_dim), generator=self.noise)
        with torch.inference_mode():
            output = (
                self.policy.predict_action_chunk(
                    {k: v.to(self.device) for k, v in batch.items()}, noise=noise.to(self.device)
                )
                .cpu()
                .numpy()
            )
        if output.shape != (count, 50, 6) or not np.isfinite(output).all():
            raise ValueError("Invalid SmolVLA action chunk")
        for sample in output[:, : self.horizon].transpose(1, 0, 2):
            if bridge:
                self.queue.append(self.fk.target(sample[0], self.std))
                continue
            targets = self.fk.start + np.deg2rad(sample[:, :5] * self.std[:5])
            grippers = self.mean[5] + sample[:, 5] * self.std[5]
            self.queue.append(self.fk.commands(targets, grippers))
        if bridge and obs["track"] == "discrete":
            move = self.fk.move(list(self.queue), obs)
            self.queue.clear()
            self.queue.append(move)
        first = self.queue[0]
        if bridge and obs["track"] == "continuous":
            first = self.fk.command(first, obs, preview=True)
        print(
            json.dumps(
                {
                    "step": obs["step"],
                    "seconds": round(time.monotonic() - start, 3),
                    "rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                    "output_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
                    "first": first,
                }
            ),
            file=sys.stderr,
            flush=True,
        )

    def act(self, obs):
        if obs["step"] == 0:
            if obs["task"] == "linked-mazes":
                if self.assisted:
                    raise ValueError("--tilt-only requires Marble Maze")
                self.fk = BridgeProjector(obs, limit_lead=self.limit_lead)
            else:
                if self.limit_lead:
                    raise ValueError("--limit-lead requires Linked Mazes")
                self.fk = Projector()
                self.fk.calibrate(obs)
        if self.assisted and not self.raised:
            if not obs["grasped"]:
                return [1.0, 1.0, -1.0, -1.0, 0.0]
            if obs["proprio"][2] < 0.060:
                lift = 0.064 / 0.045 - 1
                return [1.0, 1.0, lift, lift, 0.0]
            self.raised = True
        if not self.queue:
            self.predict(obs)
        action = self.queue.popleft()
        if isinstance(self.fk, BridgeProjector) and obs["track"] == "continuous":
            return self.fk.command(action, obs)
        return tilt_only(action) if self.assisted else action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/smolvla-model"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--tilt-only",
        action="store_true",
        help="Script pickup and hold the grips and mean height. Let the VLA steer.",
    )
    parser.add_argument("--horizon", type=int, choices=range(1, 51), default=10)
    parser.add_argument(
        "--limit-lead",
        action="store_true",
        help="Limit target lead using measured tool pose on continuous Linked Mazes.",
    )
    args = parser.parse_args()
    if args.fetch:
        fetch(args.root)
        return
    with contextlib.redirect_stdout(sys.stderr):
        worker = Worker(
            args.root, args.device, args.horizon, args.seed, args.tilt_only, args.limit_lead
        )
    for line in sys.stdin:
        with contextlib.redirect_stdout(sys.stderr):
            request = json.loads(line)
            if request["op"] == "reset":
                worker.reset()
                reply = {"ok": True}
            elif request["op"] == "act":
                reply = {"action": worker.act(request["obs"])}
            else:
                reply = {"error": "Unknown operation"}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
