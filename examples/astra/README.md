# GPT-6.3 Astra on Reasoning Bench

This example uses the Codex CLI. To evaluate Astra alongside other models with the same per-decision limits, use the [API harness](../../docs/agents.md) and select an available Astra model ID with `--model`.

Astra receives camera images and action feedback. Each call selects up to five maze moves, three direct tilt pulses or one Balance action. The [worker](worker.py) executes the plan and requests a new one when the queue is empty or a move stalls.

| Task | Astra chooses | Controller executes |
| --- | --- | --- |
| Linked Mazes | Move both pins horizontally or one pin vertically | One grid move at a time with the WidowX 250 |
| [Marble Maze](marble/) | Pick up the tray or roll the ball one cell | Grip, lift, tilt and brake with two SO-101 arms at 20 Hz |
| [Marble Maze with direct tilt](marble/#direct-tilt) | Choose roll, pitch and duration, including braking and goal hold | Pick up the tray and track the requested tilt with both arms |
| [Balance](../../tasks/balance/) | Choose a cube, a lever arm in millimetres and whether to probe or commit | A Panda transports the cube and releases the beam. The next call receives the outcome of that probe. |
| [Four Marbles](../../tasks/four_marbles/) | Choose roll, pitch and duration while keeping seated marbles in place | Two SO-101 arms pick up the tray and apply each requested tilt at 20 Hz |

Use the task defaults when launching Astra. The `track` field in saved runs records the simulator's action format, `discrete` for Linked Mazes and Balance, and `continuous` for Marble Maze and Four Marbles. All runs score the agent and its controller together.

## Linked Mazes with a WidowX 250

[Watch both episodes](replay.mp4) · [Task guide](../../tasks/linked_mazes/) · [Agent](worker.py) · [Model calls](recording/decisions.json) · [Executed moves](recording/episodes.jsonl)

GPT-6.3 Astra solved both fully visible smoke layouts with the simulated Trossen WidowX 250. This is one development pair. The held-out test split has 30 pairs.

| Layout | Result | Moves | Blocked | Model calls | Time in simulation | Time in model calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Solved | 21 | 1 | 5 | 8.388 s | 58.990 s |
| B | Solved | 30 | 0 | 7 | 11.936 s | 89.112 s |

Both layouts have a 20-move optimal route. Astra initially chose the same five moves on both. On A, the ninth move was blocked. The arm retracted, and the worker discarded the unused command and requested a new plan. On B, Astra returned to the starting column and took a longer route. These results measure the whole agent and executor on this pair. They provide no estimate of continuous joint control.

## Launch the live evaluation

Complete the [benchmark installation](../../README.md#quick-start) and install the [Codex CLI](https://developers.openai.com/codex/cli/). Run from the repository root with an account that can use [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra). The recorded run used Codex CLI 0.174.0.

```bash
codex login status
sh examples/astra/run.sh --task linked-mazes --live
sh examples/astra/run.sh --task marble-maze --robot so101 --live
sh examples/astra/run.sh --task marble-maze --robot so101 --maze precision --direct-tilt --live
sh examples/astra/run.sh --task balance --level 4 --live
sh examples/astra/run.sh --task balance --level 4 --camera-only --live
sh examples/astra/run.sh --task four-marbles --live
```

If needed, run `codex login` once. The launcher uses the local benchmark environment under `.venv` or falls back to `python3`. Each request sends the task prompt, camera image, measurements and move history to OpenAI through your signed-in account. Usage limits or charges depend on your account. The Linked Mazes smoke run used 12 calls. A fresh run can choose different moves and use a different number of calls.

While the window says **Waiting for policy**, physics is paused. The terminal prints each proposed sequence. Press Space to pause or resume and Esc to hide the viewer. Omit `--live` for headless evaluation with OpenGL. The terminal prints a fresh output directory for each run.

```bash
# Evaluate the same pair with opaque covers.
sh examples/astra/run.sh --occlusion hard --live

# Override the split and save a new evaluation. This runs 20 episodes.
sh examples/astra/run.sh --split dev --out runs/astra-dev
```

## Balance with a Panda

Astra chooses experiments and distances. The local Panda controller handles the approach, grip, lift and release using [motor-driven contact](../../tasks/balance/#how-the-arm-lifts-a-weight). The [Balance adapter](balance.py) requests one `probe` or `place` action. Each decision specifies a cube index and a distance in millimetres. By default Astra gets the current frame and the history of earlier probes with their numeric needle traces. With `--camera-only` it receives labelled probe images in order and no angle samples. It receives the final reference position in both modes. The worker clears its history between episodes.

Use `--level 1` for the marked positions or `--level 4` for the shifted reference and hidden ballast. The [published Balance results](../../tasks/balance/#measured-results) use a separate local predictor. The Astra adapter has offline interface tests.

## Tracking the marble from images

`sh examples/astra/run.sh --task marble-maze --maze precision --camera-only --occlusion simple --live` automatically selects direct tilt. The worker sends up to three timestamped overhead exposures, tray measurements and recent commands. It omits the nearest cell, ball coordinates and ball velocities from the prompt and previous outcomes. For a single operation per call with the same tools as other models, use [the shared model command](../../tasks/marble_maze/#tracking-without-ball-coordinates) instead. Report which interface you used.

## Four Marbles with two SO-101 arms

Run `sh examples/astra/run.sh --task four-marbles --live`. The [tilt worker](tilt.py) closes both grips, lifts the tray and automatically switches to direct tilt. Astra chooses every subsequent tilt, including braking and the final hold.

Each decision receives one 640 × 640 overhead RGB image, four marble positions and velocities, the four pocket centres and occupancy flags, tray pose and rates, grip states, wrist loads and the remaining budget. The worker keeps the last 12 pulses with the measured marble motion, occupancy and tray state after each. It clears that history between episodes.

The model can send one to three pulses per call. Each sets absolute roll and pitch in degrees from −8 to +8, for one to five 50 ms ticks. For example, this reply requests a 100 ms tilt and then a 50 ms return toward level.

```json
{"moves":[{"roll_deg":1,"pitch_deg":-0.5,"ticks":2},{"roll_deg":0,"pitch_deg":0,"ticks":1}]}
```

The full sequence runs before the next frame reaches Astra. A tilt can dislodge a seated marble. Success requires all four pockets occupied together for 400 ms with the tray raised. Sending an empty moves array ends the attempt immediately.

The [offline interface tests](../../tests/test_astra_four_marbles.py) use simulated SO-101 motion and mocked model replies. The [published smoke measurements](../../docs/baselines/four-marbles-controls.json) evaluate the separate local `precision` controller and its variants. They provide no Astra success rate.

## Verify the published Linked Mazes run offline

These commands use the saved actions and require no model calls. The video command needs OpenGL and the benchmark video extra.

```bash
source .venv/bin/activate
reasoning-bench report examples/astra/recording
reasoning-bench replay examples/astra/recording
reasoning-bench replay examples/astra/recording --case lm-0000-B --video runs/astra-B.mp4
```

## How the Linked Mazes robot receives commands

The [worker](worker.py) uses a feedback loop inspired by [Inner Monologue](https://innermonologue.github.io/). The model selects short sequences of skills. The benchmark executes each skill with inverse kinematics and MuJoCo joint servos.

1. The worker starts a fresh [non-interactive Codex call](https://developers.openai.com/codex/noninteractive/) in a temporary directory. It supplies one unmodified 1056 × 352 overhead PNG, the task goal and interface, the bar pose and velocity, grid state, remaining budget and previous move outcomes. The arm camera in the video is for viewers only.
2. A JSON schema allows up to five moves. The worker validates the response, checks the model name reported by the CLI and translates each name using the table below. An empty list ends the attempt. The model receives no solver, wall coordinates, episode ID or success path. The CLI uses read-only mode with user configuration, shell, browser, apps, plugins and web search disabled.
3. Each command goes through the normal discrete executor. After a blocked move, the agent drops the rest of the plan and observes again if the episode is still active. History and queued moves reset between episodes. The normal force, penetration, goal dwell and 48-move limits apply.

| Action name | Command | Motion |
| --- | --- | --- |
| `both_right`, `both_left` | `>`, `<` | Both pins move horizontally |
| `orange_up`, `orange_down` | `U`, `D` | The orange pin moves vertically |
| `blue_up`, `blue_down` | `u`, `d` | The blue pin moves vertically |

The standard goal is included verbatim in every planning call.

> Guide the orange and blue pins through their separate mazes to the two green goals. The pins are joined by a rigid bar. Keep both pins inside the walls and hold them still on their goals together.

See [the exact prompt builder](worker.py) for the action instructions and dynamic observations. Set `ASTRA_TRACE=1` to print per-call plan, elapsed time and SHA-256 digests on stderr. The [published decisions](recording/decisions.json) preserve proposed moves, including unexecuted moves. The [episode log](recording/episodes.jsonl) contains only commands that reached the simulator. The replay shows simulation time with inference pauses removed.
