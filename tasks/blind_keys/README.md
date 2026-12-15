# Task 03 · Blind Keys

> Play all six keys from softest to stiffest. Test them first by touch or sound.

**Which key felt softer?** All six pads look alike. Each hides a different spring. The policy must choose what to probe, remember each response and commit to a sequence. Stiffer springs resist the probe more and ring at higher frequencies.

![A Panda wrist pressing key 0 with its contact indicator lit](studio.png)

[Watch and hear the twelve presses (MP4)](replay.mp4) · [Render this Panda replay](../../docs/rendering.md) · [Compare arm presets](../../docs/robots.md#compare-embodiments)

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

![The reference probe pressing key 2 in MuJoCo, with its overhead view on the right](probe.png)

The orange ring marks contact during replay. The policy gets an overhead image between presses, after the probe has returned to its neutral position.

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

| Reference input | Test episodes | Pairs |
| --- | ---: | ---: |
| [Touch only](../../docs/baselines/keys-touch-test.json) | 60/60 | 30/30 |
| [Audio only](../../docs/baselines/keys-audio-test.json) | 60/60 | 30/30 |
| [Fixed order, sensors off](../../docs/baselines/keys-none-test.json) | 0/60 | 0/30 |

These results use the scripted `sense` policy on the reference carriage. Its fixed fallback illustrates the effect of removing all sensory information. Replay videos include synchronized tones when the audio channel is enabled.

```bash
reasoning-bench replay runs/keys-audio --case bk-0000-A --video runs/keys.mp4
```
