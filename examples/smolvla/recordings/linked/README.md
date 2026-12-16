# SmolVLA on Linked Mazes

[Watch the WidowX replay (MP4)](replay.mp4) · [Task and rules](../../../../tasks/linked_mazes/) · [Policy adapter](../../worker.py) · [Inference metadata](inference.json)

The video opens with the two attempted grid moves at ⅛ speed, then the continuous impact at 1/40 speed. At 00:10 it shows the full 25-second attempt with limited target lead beside the scripted RGB planner. The planner holds its final frame after success. All three scenes use smoke case A.

## What happened

We tested [SmolVLA Base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) without fine-tuning on the first development pair, with full visibility and the standard prompt. Both layouts start in the same position. A distant gate changes which first turn is optimal. A pair scores only when both episodes succeed.

| Policy and arm | Track | A | B | Solved |
| --- | --- | --- | --- | ---: |
| [SmolVLA, WidowX](wx250s-discrete/summary.json) | Discrete | Force limit at 0.495 s | Force limit at 0.495 s | 0/2 |
| [SmolVLA, WidowX](wx250s/summary.json) | Continuous | Force limit at 0.070 s | Force limit at 0.070 s | 0/2 |
| [SmolVLA, SO-101](so101/summary.json) | Continuous | Force limit at 0.069 s | Force limit at 0.069 s | 0/2 |
| [SmolVLA, WidowX with limited target lead](wx250s-limited/summary.json) | Continuous | 500 actions in 25 s | 500 actions in 25 s | 0/2 |
| [Scripted RGB planner, WidowX](planner/summary.json) | Continuous | Solved in 9.086 s | Solved in 9.038 s | 2/2 |

On both discrete layouts the adapter selected `D` (orange pin down), then `<` (both pins left). The blue pin hit the outer wall. The peak force of 22.82 N exceeded the 20 N cutoff before the controller could retract. In continuous control the orange pin hit the divider on the right of its starting cell. Both modes stopped on the second command.

Limiting target lead kept the peak below 10 N across both episodes. The pins moved around the first column and never advanced a full column toward the goals. The 20 N contact limit, controller, physics and time budget stayed fixed across all continuous runs. The result is specific to these adapters and this smoke pair.

## Watch locally

After [installing the worker and fetching the weights](../../README.md#run-the-pretrained-model), run from the repository root with the benchmark environment active.

```bash
sh examples/smolvla/linked.sh --limit-lead --live
sh examples/smolvla/linked.sh --discrete --live
sh examples/smolvla/linked.sh --live
sh examples/smolvla/linked.sh --so101 --live
reasoning-bench run --task linked-mazes --track continuous --policy rgb-planner --live
```

Use the first command for the longer run. Each episode has a maximum of 25 simulated seconds and can end early on a physical failure. Inference pauses the simulator, so wall time can be longer. Omit `--live` for headless runs. Set `SMOLVLA_PYTHON` and `SMOLVLA_ROOT` to reuse a separate worker environment and model cache.

Replay the recorded actions without downloading the model. The first command verifies both episodes. The second saves a normal-speed video of B.

```bash
run=examples/smolvla/recordings/linked/wx250s-limited
reasoning-bench replay "$run"
mkdir -p runs
reasoning-bench replay "$run" --case lm-0000-B --video runs/linked-B.mp4
```

## Model inputs and action mapping

> Guide the orange and blue pins through their separate mazes to the two green goals. The pins are joined by a rigid bar. Keep both pins inside the walls and hold them still on their goals together.

The model receives this prompt with a trailing newline, the 1056 × 352 overhead RGB image in its first camera slot, five normalized joint angles and a closed grip. The oblique camera and close-up are for the viewer. SmolVLA sees no map, grid indices, optimal moves or force readings. The adapter uses the measured tool pose to track the predicted targets.

The worker treats the starting pose as the SO-100 action mean and scales angle changes in degrees by the checkpoint's SO-100 standard deviations. This is an approximate calibration. On the WidowX the five axes are waist, shoulder, elbow, wrist angle and wrist rotation. Pan and wrist rotation change sign to match the SO-101 axes. Target FK holds forearm roll at its starting angle. MuJoCo IK can use all six joints. The bar is already attached, so the adapter ignores the jaw output.

Each inference predicts 50 targets. Forward kinematics on the bare URDF projects the first ten onto the bar's X, Y and yaw. The adapter never uses a layout or a route planner.

* **Discrete.** Choose the largest absolute median displacement across shared X, orange Y and blue Y. Send the corresponding signed grid move, then observe again. A zero displacement stops the attempt.
* **Continuous.** Track ten projected targets at 20 Hz before observing again. Divide pose error by 0.5 s and clip the rates to the [task limits](../../../../docs/control.md).
* **Continuous with limited lead.** Bound the requested position relative to the measured bar by 0.55 mm per translation axis and 0.003 rad in yaw at each decision. Track the difference from the previous request so the motor command cannot keep accumulating when the bar is blocked. This is a separate feedback adapter.

Each directory contains the run manifest, actions and scores. The [inference metadata](inference.json) includes the seed per episode, checkpoint hash, timings and raw output digests. The aggregate digest hashes the sequence of binary SHA-256 digests of the FP32 prediction chunks.
