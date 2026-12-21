# Domino Fork inspection camera

With `--domino-profile impact-v1 --camera inspection`, the policy gets simultaneous top, side and front images. The front camera looks under the palm, where the first domino can disappear from overhead.

| MuJoCo RGB, 512 × 512 | Previous oblique view, 35° | Front view, 29° |
| --- | --- | --- |
| Seed 2 at reset | ![Upright rows from the right](optics-reset-old.png) | ![Gaps between upright pieces from the front](optics-reset-front.png) |
| Seed 5 after the first sweep | ![Fallen row seen diagonally](optics-sweep-old.png) | ![Six fallen faces below the palm](optics-sweep-front.png) |

Both columns use identical `impact-v1` poses with coupled Panda jaws. The earlier camera pilot used stock physics and is excluded here. We replayed the Panda joint reference on level 3 seeds 2, 5 and 11. After commands 3, 7 and 11, before retraction, we counted each struck tile with a visible brass mark spanning at least two pixels along its narrow axis and confirmed its color in RGB.

| Views | Tiles meeting both checks out of 54 |
| --- | ---: |
| Top and side | 41 |
| Top, side and previous detail | 51 |
| Top, side and front | 54 |

At reset the front view separated all 90 neighboring pairs by at least 4.68 pixels. Upright faces appear edge-on and the palm can hide later rows, so the side view still matters. These counts measure visibility only. At a 1.5-pixel threshold, both three-camera setups covered all 54 tiles geometrically.

[Checks and image hashes](optics.json) include 36 images delivered through an offline agent callback. All 36 hand-contact boxes stayed out of 48 MuJoCo draw lists. Removing them produced byte-identical PNGs in 24 MuJoCo comparisons and one Cycles comparison.
