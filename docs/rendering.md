# Rendering recorded episodes

The [task directory](../tasks/) pairs a wide shot and a close-up of each arm setup. Blender Cycles renders both views from the same frame of a solved MuJoCo episode. The lighting, finishes, small edge bevels and supports under fixed arm bases are for presentation. MuJoCo determines the motion and contacts. With `--rgb`, the policy receives the MuJoCo policy image. Balance uses an oblique view to expose the dial.

The [native replay command](evaluation.md#replay-video) produces a video directly from MuJoCo and requires OpenGL. The optional exporter below runs headlessly and checks the recorded actions, final metrics and scene hash before it writes a file. Use the same checkout that recorded the episode. Version 0.4.0 changed the scene geometry and lighting. For runs from an older checkout, use that revision for exact replay.

## Example videos

The [Linked Mazes](../tasks/linked_mazes/replay.mp4) and [Marble Maze](../tasks/marble_maze/replay.mp4) videos pair a studio shot with the synchronized overhead observation. Each shows one solved smoke episode. Both controllers have access to the maps.

Both maze MP4s play at 25 frames per second. Each studio view uses every second recorded pose, held for two frames. Both overhead feeds use the full recorded frame rate. The studio camera can hide a wall behind the wrist, so use the overhead feed to follow the pins.

The [Balance replay](../tasks/balance/replay.mp4) and [Four Marbles replay](../tasks/four_marbles/replay.mp4) pair two native MuJoCo views at 25 Hz. Balance shows a level 1 probe and placement using the public needle trace. In Four Marbles, the `precision` controller steers the SO-101 arms using the four measured positions and velocities. At 7.00 s the upper-left marble is still moving inside its pocket. This is frame 175 in the [gallery](../tasks/four_marbles/).

## Reproduce the task images

Run from the repository root with the package installed and Blender 5.2 on your path. The WidowX holds the bridge, the Panda handles the cubes and the paired SO-101 arms lift both types of tray. The images and videos use the same default arms. Choose unused output paths when repeating these commands.

```bash
reasoning-bench run --task linked-mazes --robot wx250s --policy oracle --out runs/gallery/linked
reasoning-bench run --task marble-maze --robot so101 --policy oracle --out runs/gallery/marble
reasoning-bench run --task balance --level 1 --policy predict --out runs/gallery/balance
reasoning-bench run --task four-marbles --robot so101 --policy precision --out runs/gallery/four

reasoning-bench replay runs/gallery/balance --case bal1-0000-B --video runs/gallery/balance.mp4
reasoning-bench replay runs/gallery/four --case fm-0000-A --video runs/gallery/four.mp4

python tools/export_studio.py runs/gallery/linked --case lm-0000-A --out runs/gallery/linked.json
python tools/export_studio.py runs/gallery/marble --case mm-0000-A --out runs/gallery/marble.json
python tools/export_studio.py runs/gallery/balance --case bal1-0000-B --out runs/gallery/balance.json
python tools/export_studio.py runs/gallery/four --case fm-0000-A --out runs/gallery/four.json

render_task_views() {
  blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    "runs/gallery/$1.json" --frame "$2" --view arms --width 1440 --samples 48 --out "runs/gallery/$1-arms.png"
  blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    "runs/gallery/$1.json" --frame "$2" --view detail --width 1056 --samples 48 --out "runs/gallery/$1-detail.png"
}
render_task_views linked 93
render_task_views marble 101
render_task_views balance 108
render_task_views four 175
```

The [level 4 comparison](../tasks/balance/pair.mp4) shows two synchronized Balance simulations. It omits handovers and slows the free swings to one fifth speed. The angle labels come from MuJoCo. Reproduce it with the video extra installed and an OpenGL context.

```bash
python tools/render_balance_pair.py --out runs/gallery/pair.mp4
```

[Export](../tools/export_studio.py) stores world poses in metres and unit quaternions, plus mesh geometry. [Render](../tools/render_studio.py) uses a separate close-up camera for each task.

### Precision turn close-up

The [precision replay](../tasks/marble_maze/precision.mp4) shows both MuJoCo views at 25 frames per second. The [studio close-up](../tasks/marble_maze/precision.png) uses frame 149 just before the turn beside the pit.

```bash
reasoning-bench run --task marble-maze --maze precision --robot so101 --policy oracle --out runs/precision
reasoning-bench replay runs/precision --case mp-0000-A --video runs/precision.mp4
python tools/export_studio.py runs/precision --case mp-0000-A --out runs/precision.json
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/precision.json --frame 149 --view detail --width 1152 --samples 48 --out runs/precision.png
```

## Render a sequence

This example renders the classic Marble Maze recording from the gallery above on a CPU. Add `--device METAL`, `--device CUDA` or another supported Cycles device to accelerate rendering. FFmpeg encodes the numbered PNG frames at 25 frames per second.

```bash
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/gallery/marble.json --frame all --width 960 --samples 16 --out runs/marble-frames
ffmpeg -n -framerate 25 -i runs/marble-frames/%04d.png \
  -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart runs/studio-marble.mp4
```
