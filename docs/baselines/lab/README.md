# Panda lab experiments

[Task gallery and commands](../../../tasks/lab/) · [Joint-control campaign](seed-2/) · [Hybrid first attempts](astra.json) · [Physics checks](reference.json) · [Design history](design/cycle.json)

Recorded with the signed-in Codex CLI, model `gpt-6.3-astra`, Python 3.12 and MuJoCo 3.14.0 during development of Reasoning Bench 0.11.0. Exact numerical replay can depend on the MuJoCo build and platform.

| Experiment | Outcome | Interpretation |
| --- | --- | --- |
| [Seed 1](seed-1/), level 3, hybrid | 15 of 16 on the first attempt | One episode per preset, up to eight model calls, no previous attempt supplied. |
| [Seed 2](seed-2/), level 3, joints | 15 of 16 passed both time steps on the first attempt | One episode per preset, up to six calls. Seven cleared the initial review. See the [complete revision history](seed-2/summary.json) for retries and new views. |
| [Seed 0](development/), level 3, hybrid | 16 successful examples | Development cases include retries and simulator revisions. These are demonstrations. |
| [Twin Pin, joints](development/twin-pin-joints/) | 9 commands | Astra received candidate IK trajectories. |
| [Twin Pin, servo](development/twin-pin-servo/) | 8 commands in 7 calls | Astra received a Jacobian and measured feedback. The original 2 ms integration failed the finger velocity check. |
| [Generated five-beam structure](development/five-beams-joints/) | 49 joint commands | The actor selected and transmitted explicit targets with an IK library. The physical replay passed. The visual rating was 3/5. |
| [Seed 0, privileged reference](reference.json) | 48 of 48 task/level combinations | Each ran at two integration steps, with an additional idle control. No model decisions are counted here. |

## Where the agent struggled

In [Impact Relay](seed-1/relay-impact/episode.json) the agent chose a 240 ms stroke. The blue puck stopped at x = 78.1 mm, outside the 11 mm tolerance around x = 33 mm. The task allows one strike. In a [separate retry](development/relay-retry/episode.json) with the observed miss, the model chose 320 ms and succeeded. The first-attempt score retains the failure.

The 16 episodes sample only one additional seed per task. They are public and include numeric observations, a task description and a library of named strokes. They cannot establish generalization, vision-only performance, or a need for a particular model architecture. Keep scores for hybrid, joints and servo separate.

## A physics failure caught after insertion

The original Twin Pin servo trial reached the socket but [failed the numerical audit](development/twin-pin-servo/audit.json). A finger reached 1.6261 times its configured speed at 2 ms. The same trajectory stayed below the limit at 1 ms and 0.5 ms, with peak ratios 0.8333 and 0.4253. The current task uses 1 ms and checks 0.5 ms. All four archived Twin Pin episodes include a `refined-audit.json` with that comparison. These are re-integrations of the original commands. The actor did not see the refined states during those runs.

## What the reviewer saw

The [design log](design/cycle.json) includes the initial eight rounds and the continuation through round 25. The initial structure passed a [separate hybrid review](development/five-beams/verdict.json) with 4/5 on both criteria. The [joint replay](development/five-beams-joints/inspection/verdict.json) and [servo insertion](development/twin-pin-servo/inspection/verdict.json) each scored 4/5 for physics and 3/5 for visuals. Neither clears the default visual threshold. The reviewer used a separate session of the same model. The [continuation](seed-2/#generated-structures) reports sensitivity to small placement errors and inconsistent ratings of identical images.

[![Side views of each release in the joint demonstration](development/five-beams-joints/inspection/releases.png)](development/five-beams-joints/inspection/)

The camera sheets show simulated states and measured hand forces. The gripper occludes some support surfaces, the contact model approximates compliance, and lighting differs from hardware. No physical robot was tested. The original seed 0 and seed 1 runs predate the addition of a bench surround to the profile and close-up cameras. This render-only change replaces the black horizon outside the work area.

## Verify the evidence

Run from the repository root with the package installed. Replays use recorded commands and require no model credentials.

```bash
reasoning-bench replay docs/baselines/lab/seed-1/relay-impact
reasoning-bench replay docs/baselines/lab/development/relay-retry
reasoning-bench replay docs/baselines/lab/development/twin-pin-servo
reasoning-bench transcript docs/baselines/lab/development/five-beams-joints
python tools/check_lab.py --out runs/new-reference.json
```

Each `episode.json` contains the goal, initial state, executed actions, resulting observations and final telemetry. A verified replay can faithfully reproduce a failed episode. In `astra.json`, `verified` means the trajectory passed the physical audit including task success. Some early development logs retain model identity, timing and executed commands only. Their `recording_note` flags the missing raw replies. The seed 1 records include response batches.
