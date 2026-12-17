# SmolVLA on Linked Mazes and Marble Maze

[Watch Linked Mazes](recordings/linked/replay.mp4) · [Linked Mazes results and commands](recordings/linked/) · [Marble Maze results](#marble-maze) · [Install the worker](#run-the-pretrained-model)

After setting up the worker below, use `sh examples/smolvla/linked.sh --limit-lead --live` for the continuous WidowX demo. This adapter limits how far the controller pushes ahead of the measured tool. Both recorded runs used all 500 actions.

## Marble Maze

We ran the pretrained [SmolVLA Base checkpoint](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) without fine-tuning. The task used [two SO-101 followers](../arms/) with passive pitch at the handles. Both variants of the smoke pair used the same prompt, robot, scoring rules and 30 s time budget.

| Policy | mm-0000-A | mm-0000-B | Solved |
| --- | --- | --- | ---: |
| [SmolVLA controlling all five commands](recordings/zero-shot/summary.json) | Released a handle at 1.250 s | Lowered the tray too far at 9.448 s | 0/2 |
| [SmolVLA steering after scripted pickup](recordings/tilt-only/summary.json) | Timed out at 30 s | Timed out at 30 s | 0/2 |
| [Scripted oracle with the map](recordings/oracle/summary.json) | Solved in 8.072 s | Solved in 8.553 s | 2/2 |

The second run isolates steering. Its script closes both latches, lifts the tray and maintains the grip commands and a requested mean height of 64 mm. SmolVLA supplies roll and differential lift. Both trials ended with the tray still held above the table.

This is one smoke pair with a single-arm model adapted for a two-handed task. The result depends on the camera, joint calibration, action mapping and timing. It gives no estimate of performance for a VLA trained directly on bimanual manipulation.

## Replay without model weights

These Marble Maze recordings use v2 physics. For exact replay use the [0.8.0 checkout](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db) in a separate environment. New runs on main use v3 wrist compensation and contact parameters.

After the [benchmark installation](../../README.md#quick-start), run from the repository root. The recordings contain the exact actions accepted by the simulator. Replay checks the scene, results and scores. The video follows simulated time.

```bash
reasoning-bench replay examples/smolvla/recordings/zero-shot
reasoning-bench replay examples/smolvla/recordings/tilt-only
reasoning-bench replay examples/smolvla/recordings/oracle
mkdir -p runs
reasoning-bench replay examples/smolvla/recordings/zero-shot \
  --case mm-0000-B --video runs/smolvla-B.mp4
```

## Run the pretrained model

Keep the benchmark environment active. Install the [LeRobot worker](worker.py) in a second environment and fetch the pinned files once. The worker verifies SHA-256 hashes before loading the model. The repository contains no weights.

```bash
python3.12 -m venv runs/smolvla-env
worker=runs/smolvla-env/bin/python
"$worker" -m pip install -r examples/smolvla/requirements.txt
"$worker" examples/smolvla/worker.py --fetch

reasoning-bench run --task marble-maze --robot so101 --passive-pitch \
  --split smoke --rgb --timeout 180 --name SmolVLA-SO101-two-arm-zero-shot \
  --policy "exec:$worker -u examples/smolvla/worker.py" --out runs/vla-full

reasoning-bench run --task marble-maze --robot so101 --passive-pitch \
  --split smoke --rgb --timeout 180 --name SmolVLA-SO101-scripted-pickup-tilt-only \
  --policy "exec:$worker -u examples/smolvla/worker.py --tilt-only" --out runs/vla-steer

reasoning-bench run --task marble-maze --robot so101 --passive-pitch \
  --split smoke --policy oracle --out runs/vla-control
```

Add `--live` to a run to watch it on a desktop. The recorded CPU runs took about 0.9 s per inference for 0.5 s of simulated actions. Inference pauses the simulator. Use a video replay to see the ball at 1× speed.

## Watch an untimed attempt

After installing the worker and fetching the model, run one live attempt on a desktop. The first command gives SmolVLA all five controls. The second keeps the tray raised while the model steers.

```bash
python examples/smolvla/untimed.py --case mm-0000-B
python examples/smolvla/untimed.py --case mm-0000-B --tilt-only
```

The simulation runs until the marble settles on the goal or a physical failure ends the attempt. Dropping below 35 mm after lifting or releasing a handle can end a run within seconds. A policy that never reaches a terminal state can run indefinitely. Press Space to pause or resume. Esc, closing the window or Ctrl+C stops the demo.

The demo writes its setup, action history and outcome to a separate directory under `runs/`. It has no benchmark score. Standard `reasoning-bench run` evaluations keep the 600-action limit. The worker timeout applies to an individual inference request.

## How the adapter works

* **Observation.** Each arm receives the same overhead RGB frame, the task prompt prefixed with its side, its five joint angles and a grip state. Only the first camera input is populated. The adapter uses the initial wrist heights for calibration. It ignores the numeric marble state, wrist loads and layout. The assisted variant also reads the grasp flag and tray height during pickup.
* **Inference.** The [single-arm model](https://huggingface.co/lerobot/smolvla_base) processes both arms in a batch with shared weights. Each prediction yields 50 six-dimensional targets per arm. The worker executes the first ten at 20 Hz and observes again. The arms have no learned coordination channel.
* **Calibration.** The checkpoint supplies SO-100 action statistics. We approximate state normalization by aligning the starting SO-101 joint angles to the SO-100 mean and scaling changes in degrees by the published standard deviations. This approximation affects both state inputs and target decoding.
* **Control.** Forward kinematics on the [SO-101 URDF](../../reasoning_bench/assets/so101/so101.urdf) translates targets into two wrist heights and a common roll. The two predicted jaw openings become latch commands. The simulator applies its usual IK and servos. Finger contact and grasp acquisition on real hardware are outside this model.

The [inference metadata](recordings/inference.json) records the checkpoint, random seed, timings and image and output hashes. For each episode, the aggregate digest hashes the sequence of binary SHA-256 digests of the raw FP32 output chunks. Re-running inference on other devices or renderers may produce different actions. Replaying a recording skips inference.
