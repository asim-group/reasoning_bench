# GPT-6.3 Astra on Blind Keys

[Watch all six episodes](replay.mp4) · [Task and scoring](../../../tasks/blind_keys/) · [Sensor processing and prompt](../keys.py) · [Model worker](../worker.py)

> Play all six keys from softest to stiffest. Test them first by touch or sound.

We ran the same two public smoke layouts on the simulated Franka Panda in three separate runs. Astra chose all probes and plays. The camera views in the video are for spectators only.

| Sensors | Solved | Pair score | Model calls | Time in calls | Input after six taps on A | Decisions |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Touch | 2/2 | 100/100 | 4 | 27.071 s | [Force windows](recordings/touch/prompt-after-taps.txt) | [Log](recordings/touch/decisions.json) |
| Audio | 2/2 | 100/100 | 4 | 24.568 s | [Power spectra](recordings/audio/prompt-after-taps.txt) | [Log](recordings/audio/decisions.json) |
| Both | 2/2 | 100/100 | 4 | 23.634 s | [Both channels](recordings/both/prompt-after-taps.txt) | [Log](recordings/both/decisions.json) |

Across all three conditions, Astra first requested taps on keys 0 through 5. Its second call committed to the order `4 → 1 → 2 → 5 → 0 → 3` on A and `0 → 4 → 1 → 3 → 5 → 2` on B. Each episode took 12 simulated seconds. The video omits inference waits and includes a short hold on each result. The first pair is silent. The audio-only pair starts at 25.52 s and the combined pair at 51.04 s.

Either channel was sufficient on this pair. The combined run cannot establish that the model used both signals. These runs cover two unique layouts. The held-out test split has 30 pairs.

## Run live

Follow the [installation and sign-in instructions](../#launch-the-live-evaluation). Each command starts a new evaluation from the repository root using the signed-in Codex CLI. The recorded runs used `gpt-6.3-astra` with medium reasoning effort and Codex CLI 0.174.0. Usage and results may vary.

```bash
sh examples/astra/run.sh --task blind-keys --robot panda --sensors touch --live
sh examples/astra/run.sh --task blind-keys --robot panda --sensors audio --live --live-audio
sh examples/astra/run.sh --task blind-keys --robot panda --sensors both --live --live-audio
```

`--sensors` selects the information available to the policy. `--live-audio` lets the spectator hear the 200 ms tone after each completed press through `afplay` on macOS or `aplay` on Linux. Omit that flag to watch silently. The viewer pauses simulation time during **Waiting for policy**. The terminal prints the model's plans, executed actions, output folder and final score.

## What reaches the model

The worker sends the task prompt, action instructions, remaining budget and a chronological list of actions with their measurements. The signed-in model receives numeric features in text. The worker omits RGB, joint state, case ID, layout, spring constants and the target order.

- **Touch** uses the entire 400-sample normal-force trace. Each of 20 consecutive entries averages 20 ms of contact force in newtons.
- **Audio** uses 1,600 synthesized waveform samples at 8 kHz. A Fourier transform yields 5 Hz spacing. The worker omits the Nyquist endpoint and groups power into 80 bands of 50 Hz each. Each number is the percentage of that press's total spectral power. The video shows the first 1 kHz for legibility.
- **Both** includes both arrays for each press. The worker never compares keys or computes a ranking.

Each reply can contain up to six discrete `tap N` or `play N` actions. The worker runs them in order and records each completed press. A shorter plan returns control to Astra sooner. The first wrong play ends the episode immediately. Reset discards pending actions and the entire history. Use `ASTRA_TRACE=1` to print the planned moves, sensor history and prompt hashes to stderr.

## Replay offline

The saved actions can be verified without a model call or speaker output.

```bash
source .venv/bin/activate
for mode in touch audio both; do
  reasoning-bench replay "examples/astra/blind_keys/recordings/$mode"
done
```
