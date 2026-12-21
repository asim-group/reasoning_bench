# Run an LLM as the robot policy

For tasks 05–20, use the [Panda lab guide](../tasks/lab/). It covers single-episode scoring, seven-joint commands, model calls, custom policies and the design loop. The paired interface below covers tasks 01–04.

Every model gets the same public observations and robot tools for a given task. The model picks one operation at a time. MuJoCo executes the motion locally. The next request contains the measured outcome, so a model can change its plan after hitting a wall, seeing the needle swing or overshooting a turn.

This interaction takes inspiration from [RoboCurve’s Inspect Robots agent](https://github.com/robocurve/inspect-robots/tree/main/plugins/inspect-robots-agent). Reasoning Bench implements its own [agent loop](../reasoning_bench/agent.py), [robot tools](../reasoning_bench/robot_tools.py) and [API clients](../reasoning_bench/providers.py). The API routes use no provider SDK or Codex login. For a signed-in Codex CLI, choose `--model codex/gpt-6.3-astra` on any task. On the four paired tasks the CLI receives the same current measurements, RGB and operation choices as other providers. A constrained JSON reply selects one robot operation.

```bash
reasoning-bench run --task marble-maze --maze precision --camera-only --occlusion simple \
  --model codex/gpt-6.3-astra --seeds 0 --timeout 175 --max-calls 32 --live
```

## One key for several models

Follow the [installation steps](../README.md) and activate the environment. Create an [OpenRouter key](https://openrouter.ai/keys) with a spending limit. Set it in the current terminal. This example for macOS zsh reads the secret without putting it into shell history.

```zsh
read -rs 'OPENROUTER_API_KEY?OpenRouter key > ' && export OPENROUTER_API_KEY
echo
```

Choose a model supporting [tool calling](https://openrouter.ai/docs/guides/features/tool-calling) and image input. Access and prices vary by account and model. The examples use [Claude Sonnet 5.5](https://openrouter.ai/anthropic/claude-sonnet-5.5) and [Gemini 3.6 Flash](https://openrouter.ai/google/gemini-3.6-flash). [GPT-6.3 Astra](https://openrouter.ai/openai/gpt-6.3-astra) can be selected as `openrouter/openai/gpt-6.3-astra` with approved access.

```bash
reasoning-bench models
model=openrouter/anthropic/claude-sonnet-5.5

# Start with two episodes of Balance. At most four requests per episode.
reasoning-bench run --task balance --level 1 --model "$model" --live \
  --max-calls 4 --save-frames --out runs/first-agent
reasoning-bench transcript runs/first-agent
reasoning-bench replay runs/first-agent
```

`--model` selects `--policy agent`. Use a new output directory for each run or omit `--out` for a timestamp. Space pauses the viewer. Esc hides it while the evaluation continues. Physics pauses during inference, so a slow request cannot send the marble rolling out of view. The logs separate model latency and simulated motion time.

## Compare models on the same pair

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --live \
  --models openrouter/anthropic/claude-sonnet-5.5 openrouter/google/gemini-3.6-flash \
  --max-calls 64 --out runs/compare
reasoning-bench transcript runs/compare/model-01 --case mp-0000-A
reasoning-bench report runs/compare/model-02
reasoning-bench replay runs/compare/model-02
```

The runner validates credential settings, then evaluates the models sequentially on matching cases. Each model gets a fresh simulation and empty history for every episode. `comparison.json` maps model identifiers to scores. `model-01`, `model-02` and so on follow the order on the command line. The standard [paired score](evaluation.md) counts a pair only when both cases succeed. To compare robots instead, use one `--model` and several `--robots`.

The default `smoke` split contains two episodes. At 64 calls per episode the comparison above can make **256 billable requests**. Use `--max-calls` for a request limit and the provider's spending controls for a cost limit. Camera requests, invalid replies and stops consume calls. At most three rejected replies are allowed for one decision. Rejections never move the robot. An exhausted budget ends the attempt and the transcript records the reason. A transport or authentication failure interrupts the run and leaves the incomplete evaluation unscored. `--timeout` sets the API socket timeout in seconds, default 60.

## Other live runs

```bash
reasoning-bench run --task linked-mazes --occlusion partial --model "$model" --live
reasoning-bench run --task marble-maze --maze precision --occlusion medium --model "$model" --live
reasoning-bench run --task balance --level 4 --camera-only --model "$model" --live
reasoning-bench run --task four-marbles --model "$model" --live
```

### What the agent controls

| Task | Model chooses | Controller and feedback |
| --- | --- | --- |
| [Linked Mazes](../tasks/linked_mazes/) | `move` with `both_left`, `both_right`, `left_up`, `left_down`, `right_up` or `right_down` | Attempts one grid step and reports the resulting pin coordinates and whether they moved. |
| [Marble Maze](../tasks/marble_maze/) | `pick_up`, then `tilt` with roll, pitch and duration | Grips and raises both handles over 26 ticks. Tilts from −8° to +8° per axis for 1–10 ticks of 50 ms each. Returns pose and wrist loads. By default it also supplies marble position and velocity. |
| [Marble Maze servo](../tasks/marble_maze/#direct-joint-control) | `servo` with two grips, two five-element arrays and a duration | Each value in `left_mrad` and `right_mrad` adds −50 to +50 **milliradians per tick** to a motor target. Repeats for 1–10 ticks. Includes two forward Jacobians. Requires `--camera-only` and the standard SO-101 pair. |
| [Four Marbles](../tasks/four_marbles/) | The same pickup and timed tilts | Both hands move one shared tray. Feedback includes all four positions and velocities, pocket positions and occupancy. |
| [Four Marbles servo](../tasks/four_marbles/#direct-joint-control) | Two grips, ten joint increments in milliradians and a duration | The agent handles pickup and balancing using overhead or perspective RGB and robot sensors. Ball state, pocket locations, occupancy and sphere construction are withheld. |
| [Balance](../tasks/balance/) | `probe` or `place` with a zero-based cube index and distance in mm | Panda performs the grasp and transfer. A probe returns the needle response and puts the weight back. A placement commits the answer. Hidden masses and ballast remain private. |

For example, `tilt(roll_deg=1.2, pitch_deg=-0.5, ticks=8)` commands an absolute target for 400 ms. The model must decide when to brake. It can neither set marble velocity nor read a route. The runner checks the tool, field types, limits, grip state and remaining steps locally, then stops the motion immediately if the simulation ends. `stop` ends an attempt. These are bounded skills on each task's default track. A score reflects the planner and local controller together.

On [the servo track](policies.md#direct-so-101-joints), the robot tool converts milliradians to radians and repeats the incremental command for the requested duration. A command of +5 mrad for four ticks increases that motor target by 0.020 rad. No pickup or tilt tool is exposed.

On either SO-101 tray, `--servo-monitor --wrist-sensors` lets the agent reconsider a long motion. The first tick always executes. During a grasp, the runner cancels remaining repetitions when the average pad Jacobian projects a height above 72 mm for the next tick or either measured handle moment reaches 0.135 N m. The history includes the executed tick count and `result.servo_warning` with the reason, projected height and measured peak moment. The model must choose the next action. These checks use rounded robot readings. They can miss overshoot within a tick. Compare monitored trials separately and keep the same request budget.

### What the model receives

The request contains the task goal, coordinate conventions, current measurements, joint feedback where available, up to 12 recent motion results, remaining budget and the tools legal now. The agent has no shell, arbitrary code execution, private layout, simulator handle, case identifier or evaluator oracle. The goal can be replaced with `--prompt` or `--prompt-file`. This changes the instruction, while scoring still uses the original task.

| Setting | Camera input |
| --- | --- |
| `--images always` (default) | Current RGB frame at each decision. |
| `--images on-demand` | The agent can call `look` once at the current pose before acting. This costs a request and zero simulation steps. |
| `--images never` | Text measurements only. Useful with tool-calling models without vision. Cannot be combined with occlusion, `--camera-only`, `--rgb` or `--save-frames`. |
| `--camera-only` on Marble Maze | Removes numerical marble state from requests and history. Each camera request returns the latest one to three frames at 20 Hz with `image_times_ms`. The pickup includes 10 extra settling ticks, using 36 in total. |
| `--lighting panel` on camera-only Marble Maze | Integrates 16 illumination directions per policy exposure. Record the lighting condition alongside the occlusion and call limit. |
| `--camera-only` on Balance | Removes numerical needle readings. Observed probe frames remain available in order. Goal, legal choices and proprioception are still supplied. |
| `--camera-only` on Lab tasks | Withholds numerical object state, including in history and retry feedback. Keeps the goal, arm readings and control interface. |
| `--renderer cycles` on Lab tasks | Renders RGB for the actor using Blender on PATH. The default is MuJoCo. |
| `--camera perspective --renderer cycles` on Four Marbles servo | Uses Blender for [the policy camera](../tasks/four_marbles/#perspective-camera). Inertia twins share an identical first exposure. |

Occlusion only changes visibility. Choose [camera-only Marble Maze](../tasks/marble_maze/#tracking-without-ball-coordinates) or [Four Marbles servo](../tasks/four_marbles/#direct-joint-control) to withhold ball motion as well. Compare runs with the same observation settings. The [Codex example](../examples/astra/) has a different action interface and can batch moves. To compare Astra against other models, run every participant through `--models`.

## Direct API keys and private endpoints

Use the model ID issued by the selected provider. Direct APIs and OpenRouter can use different IDs for the same model. Each prefix selects one explicit route and credentials stay with that route. There is no automatic failover.

| Prefix | Environment variable | API |
| --- | --- | --- |
| `openrouter/VENDOR/MODEL` | `OPENROUTER_API_KEY` | OpenRouter |
| `openai/MODEL` | `OPENAI_API_KEY` | [OpenAI Responses](https://developers.openai.com/api/docs/guides/function-calling) |
| `anthropic/MODEL` | `ANTHROPIC_API_KEY` | [Anthropic Messages](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools) |
| `google/MODEL` or `gemini/MODEL` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [Gemini generateContent](https://ai.google.dev/gemini-api/docs/function-calling) |
| `xai/`, `mistral/`, `groq/`, `deepseek/`, `together/` | `XAI_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `TOGETHER_API_KEY` respectively | Provider Chat Completions |
| `compatible/MODEL` | `COMPATIBLE_API_KEY` | Chat Completions at the specified API root |

For a local model server with tool calling, set `COMPATIBLE_API_KEY` to its own token. Use a placeholder only if that local server accepts it. The client appends `/chat/completions`. Remote endpoints require HTTPS. Plain HTTP is allowed on loopback.

```bash
reasoning-bench run --task balance --images never --model compatible/my-local-model \
  --base-url http://127.0.0.1:8000/v1 --live
```

## Audit a run

The selected service receives the prompt, visible robot data, tool schemas, history and any requested frames. Keep sensitive data out of prompts. Check provider terms before sending data. Request logs and optional frames stay in the local run directory. Review them before sharing.

- `agent.json` records the system instruction, requested model, interface version, camera mode, timeout and request budget.
- `decisions.jsonl` records the public decision context, available tools, image hashes, decoded actions, reported model and token counts when supplied, timing, rejection or stop reason and measured motion outcomes. It omits HTTP credentials and private model reasoning. Token counts are diagnostic and can be incomplete.
- `--save-frames` stores the sent PNGs under `frames/` by SHA-256. The default retains only the hashes.
- `run.json`, `episodes.jsonl` and `summary.json` use the ordinary benchmark format. `transcript`, `report` and `replay` work without API credentials. Replay verifies the simulator actions and outcomes. It does not rerun inference.
