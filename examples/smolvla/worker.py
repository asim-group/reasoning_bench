"""SmolVLA Base as two single-arm policies for the simulated SO-101 tray task."""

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


class Projector:
    """Map two joint trajectories to handle heights and their common roll using FK."""

    def __init__(self):
        # This is the bare follower. No tray, layouts, task state or planner.
        robot = ET.parse(URDF).getroot()
        for link in robot.findall("link"):
            for geom in link.findall("visual") + link.findall("collision"):
                link.remove(geom)
        self.model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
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
    def __init__(self, root, device, horizon, seed, assisted=False):
        self.assisted = assisted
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
        self.fk = Projector()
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
        rgb = (
            torch.from_numpy(frame)
            .permute(2, 0, 1)
            .float()
            .div_(255)
            .unsqueeze(0)
            .repeat(2, 1, 1, 1)
        )
        # No SO-101 calibration accompanies this single-arm checkpoint. Align
        # each measured start posture with the published mean SO-100 action.
        joints = np.asarray(obs["robot"]["qpos"]).reshape(2, 5)
        state = np.empty((2, 6), np.float32)
        state[:, :5] = np.rad2deg(joints - self.fk.start) / self.std[:5]
        state[:, 5] = (100 * np.logical_not(obs["grips"]) - self.mean[5]) / self.std[5]
        text = [f"{side.title()} arm. " + obs["prompt"].strip() + "\n" for side in SIDES]
        cfg = self.policy.config
        tokens = self.tokenizer(
            text,
            max_length=cfg.tokenizer_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        batch = {
            "observation.images.camera1": rgb,
            "observation.state": torch.from_numpy(state),
            "observation.language.tokens": tokens.input_ids,
            "observation.language.attention_mask": tokens.attention_mask.bool(),
        }
        noise = torch.randn((2, cfg.chunk_size, cfg.max_action_dim), generator=self.noise)
        with torch.inference_mode():
            output = (
                self.policy.predict_action_chunk(
                    {k: v.to(self.device) for k, v in batch.items()}, noise=noise.to(self.device)
                )
                .cpu()
                .numpy()
            )
        if output.shape != (2, 50, 6) or not np.isfinite(output).all():
            raise ValueError("Invalid SmolVLA action chunk")
        for sample in output[:, : self.horizon].transpose(1, 0, 2):
            targets = self.fk.start + np.deg2rad(sample[:, :5] * self.std[:5])
            grippers = self.mean[5] + sample[:, 5] * self.std[5]
            self.queue.append(self.fk.commands(targets, grippers))
        print(
            json.dumps(
                {
                    "step": obs["step"],
                    "seconds": round(time.monotonic() - start, 3),
                    "rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                    "output_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
                    "first": self.queue[0],
                }
            ),
            file=sys.stderr,
            flush=True,
        )

    def act(self, obs):
        if obs["step"] == 0:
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
    args = parser.parse_args()
    if args.fetch:
        fetch(args.root)
        return
    with contextlib.redirect_stdout(sys.stderr):
        worker = Worker(args.root, args.device, args.horizon, args.seed, args.tilt_only)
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
