# Blind Brake review

**The first prototype allowed calibration after launch.** I replayed the public launch vectors first, with known durations of 350 and 290 ms respectively, then the unmodified rear probe. Both level-3 seeds 0 and 1 passed. The rear pucks were still at their starting coordinates when the front blue stopped. The original predicate only checked the final arrangement. The [revised contact rule](../../tasks/lab/blind_brake.py) and [reverse-order regression](../../tests/test_blind_brake.py) now reject both runs.

## What Astra actually did

The two first-attempt runs used the Panda joint templates and a target at (50, −62) mm with a 4.5 mm radius. Within each run Astra sent identical action sequences across twins.

| Local run | Launch on both seeds | Final front blue x, seeds 0 and 1 | Solved | Both solved |
| --- | --- | --- | --- | --- |
| `brake-001` | 270 ms | 93.9, 56.5 mm | 0/2 | No |
| `brake-cycles-001` | 280 ms | 86.9, 52.9 mm | 1/2 | No |

One pair cannot establish a renderer effect. The successful launch required no change in response to the probe.

## Detectability and shortcuts

The [actor](../../tasks/lab/experiment.py) receives no seed, mass assignment or private timing. Prompts, initial measurements, public joint templates and the first four movement records matched. After movement five the rear amber x was −8.8 or −4.0 mm, and the rear blue x was 60.1 or 61.6 mm. Either coordinate alone separates these two cases at the supplied 0.1 mm resolution.

A controller using only public observations online solved **8/8** level-3 seeds 0–7 without images. I preloaded the reference timings offline. For ascending marks 50, 55, 60 and 65 mm, use 350, 340, 320, 320 ms when rear amber x is below −6 mm and 290, 270, 270, 250 ms otherwise. This measures memorization capacity. Friction and mass covary, so the policy can skip estimating either quantity.

## Camera audit and priorities

I verified all eight Cycles frames against the hashes logged at inference. The initial MuJoCo images were byte-identical across twins. Initial Cycles images differed at 39 overhead and 58 side pixels by at most one intensity unit. Test repeated renders before treating this as a reliable cue. After the probe the overhead amber centers differ by roughly five pixels, blue by two.

1. Require a completed rear collision and settled reading before the first front impact. Reject reversed trials and direct hand-to-blue contact. Score both twins together.
2. Cross ballast and drag independently. Hold out target distances and contact conditions. Compare against frozen commands, a one-coordinate lookup and swapped probe readings.
3. In the overhead view the clear cover reads as darkened rails. Add a visible leading edge. The [target artwork](../../tasks/lab/pucks.py) draws a 3 mm center over a 2.5 mm inner disc, making the tightest ring look solid. Reduce the center mark and keep the radius legible. The side view shows the guard but the rear blue protrudes 9 mm past its entrance at reset. Verify access with the actual finger geometry.
