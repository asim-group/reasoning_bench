# Rendering recorded episodes

The [task directory](../tasks/) pairs a wide shot and a close-up of each arm setup. Blender Cycles renders both views from a solved MuJoCo episode. The two Balance views show different moments so you can see both the grasp and the free swing. The lighting, finishes, small edge bevels and supports under fixed arm bases are for presentation. MuJoCo determines the motion and contacts. With `--rgb`, the policy receives the MuJoCo policy image. Balance uses an oblique view to expose the dial.

The [native replay command](evaluation.md#replay-video) produces a video directly from MuJoCo and requires OpenGL. The optional exporter below runs headlessly and checks the recorded actions, final metrics and scene hash before it writes a file. Use the same checkout that recorded the episode. Version 0.4.0 changed the scene geometry and lighting. For runs from an older checkout, use that revision for exact replay.

## Example videos

All example videos play at 25 frames per second. [Linked Mazes](../tasks/linked_mazes/replay.mp4) pairs a studio shot with the synchronized overhead observation. The studio shot uses every second recorded pose, held for two frames. The overhead feed uses the full recorded frame rate. Use it to follow the pins when the wrist hides a wall.

[Marble Maze](../tasks/marble_maze/replay.mp4) and [Precision turns](../tasks/marble_maze/precision.mp4) show the two native MuJoCo views. The left camera follows the arm setup and the right camera shows the overhead policy view. Both videos show the scripted controller solving one SO-101 smoke episode with map access.

The [Balance replay](../tasks/balance/replay.mp4) and [Four Marbles replay](../tasks/four_marbles/replay.mp4) pair two native MuJoCo views at 25 Hz. Balance shows two level 1 probes and a final placement using the public needle trace. In Four Marbles, the `precision` controller steers the SO-101 arms using the four measured positions and velocities. At 7.00 s the upper-left marble is still moving inside its pocket. This is frame 175 in the [gallery](../tasks/four_marbles/).

## Reproduce the task images

Run from the repository root with the [video extra](../README.md#quick-start) installed and Blender 5.2 on your path. The WidowX holds the bridge, the Panda handles the cubes and the paired SO-101 arms lift both types of tray. The images and videos use the same default arms. Choose unused output paths when repeating these commands.

The Balance stills were captured on [0.9.0](https://github.com/asim-group/reasoning_bench/tree/1e87b7a0e149e84566f835126adc314e94eb678e) at frames 182 and 281. The [updated brake timing](../tasks/balance/#when-the-beam-starts-moving) brings the free swing forward. Frame 220 now shows the corresponding part of the first probe.

The Marble Maze stills use [0.8.0](https://github.com/asim-group/reasoning_bench/tree/71494477803b61813043d6626b68c3986cc770db) at frame 101 for classic and 149 for precision. The updated wrist controller changes the timing slightly. The commands below use the nearest marble positions in the new replays, at frames 100 and 146 respectively.

```bash
reasoning-bench run --task linked-mazes --robot wx250s --policy oracle --out runs/gallery/linked
reasoning-bench run --task marble-maze --robot so101 --policy oracle --out runs/gallery/marble
reasoning-bench run --task balance --level 1 --policy predict --out runs/gallery/balance
reasoning-bench run --task four-marbles --robot so101 --policy precision --out runs/gallery/four

reasoning-bench replay runs/gallery/marble --case mm-0000-A --video runs/gallery/marble.mp4
reasoning-bench replay runs/gallery/balance --case bal1-0000-B --video runs/gallery/balance.mp4
reasoning-bench replay runs/gallery/four --case fm-0000-A --video runs/gallery/four.mp4

python tools/export_studio.py runs/gallery/linked --case lm-0000-A --out runs/gallery/linked.json
python tools/export_studio.py runs/gallery/marble --case mm-0000-A --out runs/gallery/marble.json
python tools/export_studio.py runs/gallery/balance --case bal1-0000-B --out runs/gallery/balance.json
python tools/export_studio.py runs/gallery/four --case fm-0000-A --out runs/gallery/four.json

render_task_view() {
  blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    "runs/gallery/$1.json" --frame "$2" --view "$3" --width "$4" --samples "$5" --out "runs/gallery/$1-$3.png"
}
render_task_view linked 93 arms 1440 48
render_task_view linked 93 detail 1056 48
render_task_view marble 100 arms 1440 48
render_task_view marble 100 detail 1056 48
render_task_view balance 182 arms 1440 40
render_task_view balance 220 detail 1440 40
render_task_view four 175 arms 1280 32
render_task_view four 175 detail 1056 32
```

The [level 4 comparison](../tasks/balance/pair.mp4) shows two synchronized Balance simulations. It omits handovers and slows the free swings to one fifth speed. The angle labels come from MuJoCo. Reproduce it with the video extra installed and an OpenGL context.

```bash
python tools/render_balance_pair.py --out runs/gallery/pair.mp4
```

[Export](../tools/export_studio.py) stores world poses in metres and unit quaternions, plus mesh geometry. [Render](../tools/render_studio.py) uses a separate close-up camera for each task.

### Precision turn close-up

The [precision replay](../tasks/marble_maze/precision.mp4) shows both MuJoCo views at 25 frames per second. The [studio close-up](../tasks/marble_maze/precision.png) shows the approach to the turn beside the pit.

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --policy oracle --out runs/precision
reasoning-bench replay runs/precision --case mp-0000-A --video runs/precision.mp4
python tools/export_studio.py runs/precision --case mp-0000-A --out runs/precision.json
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/precision.json --frame 146 --view detail --width 1152 --samples 48 --out runs/precision.png
```

## Render a sequence

This example renders the classic Marble Maze recording from the gallery above on a CPU. Add `--device METAL`, `--device CUDA` or another supported Cycles device to accelerate rendering. FFmpeg encodes the numbered PNG frames at 25 frames per second.

```bash
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/gallery/marble.json --frame all --width 960 --samples 16 --out runs/marble-frames
ffmpeg -n -framerate 25 -i runs/marble-frames/%04d.png \
  -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart runs/studio-marble.mp4
```
