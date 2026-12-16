# Task 03 · Blind Keys

> Play all six keys from softest to stiffest. Test them first by touch or sound.

![Franka Panda pressing key 3 with the contact indicator lit](studio.png)

[Panda close-up](detail.png) · [Render the pictured arm](../../docs/rendering.md#reproduce-the-task-images) · [Watch and hear the twelve presses (MP4)](replay.mp4) · [Compare arms](../../docs/robots.md#compare-embodiments)

## Modalities and embodiment

| Setting | Evaluation setup |
| --- | --- |
| Default embodiment | Franka Panda (`--robot panda`). A seven-joint arm carries a single probe. The controller executes a standardized press. |
| Default URDF | [panda.urdf](../../reasoning_bench/assets/panda/panda.urdf) · `link0` to `hand`. The [benchmark adaptation](../../reasoning_bench/assets/panda/) uses the MuJoCo Menagerie model. |
| Intended modalities | Language and either normal contact force (`--sensors touch`), synthesized audio (`audio`) or both (`both`, the default). Use `none` for the control. |
| Other observations | Rounded resting tool state. Optional overhead RGB (`--rgb`) between presses. The policy receives no raw arm joint traces during a press. |
| Alternatives | `--robot taku`, `--robot carriage` or a [custom chain](../../docs/robots.md#a-custom-arm). |

## What it tests

**Active sensing and physical property inference.** All six keys look alike. A stiffer spring pushes back harder under the standard press. Comparing the responses lets a policy rank the springs. [Su et al. (2012)](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00007/full) studied how a robot can estimate compliance through exploratory touch.

**Auditory discrimination.** Contact excites a simulated resonator. A stiffer key produces a higher tone. In [*Tapping into Touch*](https://people.csail.mit.edu/etorresj/PubDownload/tappingintotouch.pdf), Torres-Jara, Natale and Fitzpatrick used a robot's taps to collect sounds for object recognition. Our task uses synthesized tones to make stiffness ordering reproducible.

**Memory and ordering.** Only the last press is returned. The policy must associate readings with key IDs before committing to the ordered sequence. Compare the correct prefix, probe count and pair success across sensor settings. A high score with both sensors enabled cannot establish multimodal fusion. The scripted controller can solve this task with either channel alone.

## Run GPT-6.3 Astra live

The [Astra agent](../../examples/astra/blind_keys/) chose the probes and the final order on the same smoke pair with touch, audio and both. It solved 2/2 in each condition. The model received numeric sensor features and no camera image. [Watch the six episodes](../../examples/astra/blind_keys/replay.mp4) or run a fresh evaluation with a signed-in Codex CLI.

```bash
sh examples/astra/run.sh --task blind-keys --robot panda --sensors touch --live
sh examples/astra/run.sh --task blind-keys --robot panda --sensors audio --live --live-audio
sh examples/astra/run.sh --task blind-keys --robot panda --sensors both --live --live-audio
```

The optional `--live-audio` flag plays the tone after each completed press through `afplay` on macOS or `aplay` on Linux. Removing it silences the viewer without changing the model inputs.

## Try one pair

```bash
reasoning-bench run --task blind-keys --policy sense --sensors touch --split smoke --out runs/keys-touch
reasoning-bench replay runs/keys-touch
reasoning-bench run --task blind-keys --policy sense --sensors audio --split smoke --out runs/keys-audio
```

Expect **2/2 episodes and 1/1 pair** in each run on the default Panda arm. The `sense` baseline taps every key once. It sorts by mean force over the last 40 ms of the hold, or by dominant frequency with audio alone. With `--sensors none` it simply plays keys 0 through 5. The privileged `oracle` receives the answer.

## Actions

Read each row from left to right. Keys 0, 1, 2 are nearest the viewer and 3, 4, 5 are farthest away.

| Return | Effect |
| --- | --- |
| `"tap 3"` | Probe key 3 without committing it. Repeated taps count toward the six allowed probes. |
| `"play 3"` | Press key 3 as the next answer. The first wrong play ends the episode. |
| `"stop"` | End the attempt. |

Use any ID from 0 to 5. The discrete track allows **12 actions**. Each press takes one simulated second and returns the tool to the same hover position.

## Observations

![The Panda probe pressing key 3 in MuJoCo, with its overhead view on the right](probe.png)

The orange ring marks contact during replay. With `--rgb`, the policy gets an overhead image between presses, after the probe returns to its neutral position.

Choose `--sensors both` (default), `touch`, `audio` or `none`. Enabled channels start as empty lists and then contain **only the last press**. Disabled channels are absent. Save each reading with its key ID and clear memory on reset.

| [Policy input](../../docs/policies.md) | Contents |
| --- | --- |
| `obs["touch"]` | 400 normal contact force samples in newtons at 1 kHz across descent, hold and retraction |
| `obs["audio"]` | 1,600 mono samples of dimensionless amplitude at 8 kHz |
| `obs["proprio"]` | Resting tool `[x, y, z, vx, vy, vz]` in metres and m/s, rounded to three decimals |
| `obs["rgb"]` | Optional 640 × 640 overhead view between presses with `--rgb` |

## Variations and limits

Every pair changes the key at every rank while preserving the number of row changes in the answer. Across 30 test pairs each key appears at each rank ten times. The [score](../../docs/scoring.md) counts pairs solved on both variants. Mean probes and mean correct prefix show exploration cost and how far the policy got.

MuJoCo simulates contact during a fixed press trajectory. A damped resonator synthesizes audio from spring stiffness and peak contact force. The task isolates sensory inference and memory. It does not evaluate finger control or model microphone noise.

## Sensory controls

The scripted `sense` policy was evaluated separately on the default Panda and the reference carriage. Each entry links to its run summary and shows episodes solved, then pairs solved.

| Sensor condition | Panda · episodes, pairs | Carriage · episodes, pairs |
| --- | ---: | ---: |
| Touch only | [60/60, 30/30](../../docs/baselines/keys-panda-touch-test.json) | [60/60, 30/30](../../docs/baselines/keys-touch-test.json) |
| Audio only | [60/60, 30/30](../../docs/baselines/keys-panda-audio-test.json) | [60/60, 30/30](../../docs/baselines/keys-audio-test.json) |
| Fixed order, sensors off | [0/60, 0/30](../../docs/baselines/keys-panda-none-test.json) | [0/60, 0/30](../../docs/baselines/keys-none-test.json) |

With both sensors disabled, the baseline plays keys in numerical order. Its score measures this particular fallback. In all 40 Panda pairs, the sensor-disabled observations matched across partners both at reset and after the same tap on key 0, including RGB.

```bash
for channel in touch audio none; do
  reasoning-bench run --task blind-keys --policy sense --sensors "$channel" --split test
done
reasoning-bench replay runs/keys-audio --case bk-0000-A --video runs/keys.mp4
```
