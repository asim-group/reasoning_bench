# Rendering recorded episodes

The [task directory](../tasks/) pairs a wide shot and a close-up of each arm setup. Blender Cycles renders both views from the same frame of a solved MuJoCo episode. The lighting, finishes, small edge bevels and supports under fixed arm bases are for presentation. MuJoCo determines the motion and contacts. With `--rgb`, the policy receives the overhead MuJoCo image.

The [native replay command](evaluation.md#replay-video) produces a video directly from MuJoCo and requires OpenGL. The optional exporter below runs headlessly and checks the recorded actions, final metrics and scene hash before it writes a file. Use the same checkout that recorded the episode. Version 0.4.0 changed the scene geometry and lighting. For runs from an older checkout, use that revision for exact replay.

## Example videos

The [Linked Mazes](../tasks/linked_mazes/replay.mp4), [Marble Maze](../tasks/marble_maze/replay.mp4) and [Blind Keys](../tasks/blind_keys/replay.mp4) videos pair a studio shot with the synchronized overhead observation. Each contains one solved smoke episode. The maze controllers have access to the maps. The Blind Keys controller probes all six keys before playing the answer.

All MP4s play at 25 frames per second. Each studio view uses every second recorded pose, held for two frames. All three overhead feeds use the full recorded frame rate. The studio camera can hide a wall behind the wrist, so use the overhead feed to follow the pins.

## Reproduce the task images

Run from the repository root with the package installed and Blender 5.2 on your path. The WidowX holds the bridge, the two SO-101 arms lift the tray and the Panda presses key 3. The images and videos use the same default arms. Choose unused output paths when repeating these commands.

```bash
reasoning-bench run --task linked-mazes --robot wx250s --policy oracle --out runs/gallery/linked
reasoning-bench run --task marble-maze --robot so101 --policy oracle --out runs/gallery/marble
reasoning-bench run --task blind-keys --robot panda --policy sense --sensors both --out runs/gallery/keys

python tools/export_studio.py runs/gallery/linked --case lm-0000-A --out runs/gallery/linked.json
python tools/export_studio.py runs/gallery/marble --case mm-0000-A --out runs/gallery/marble.json
python tools/export_studio.py runs/gallery/keys --case bk-0000-A --out runs/gallery/keys.json

render_task_views() {
  blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    "runs/gallery/$1.json" --frame "$2" --view arms --width 1440 --samples 48 --out "runs/gallery/$1-arms.png"
  blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    "runs/gallery/$1.json" --frame "$2" --view detail --width 1056 --samples 48 --out "runs/gallery/$1-detail.png"
}
render_task_views linked 93
render_task_views marble 101
render_task_views keys 85
```

[Export](../tools/export_studio.py) stores world poses in metres and unit quaternions, plus mesh geometry and key contacts. [Render](../tools/render_studio.py) uses a separate close-up camera for each task. The contact lamp on Blind Keys follows the recorded collision.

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

The example uses a CPU. Add `--device METAL`, `--device CUDA` or another supported Cycles device to accelerate rendering. FFmpeg encodes the numbered PNG frames at 25 frames per second.

```bash
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/gallery/keys.json --frame all --width 960 --samples 16 --out runs/key-frames
reasoning-bench replay runs/gallery/keys --case bk-0000-A --video runs/native-keys.mp4
ffmpeg -n -framerate 25 -i runs/key-frames/%04d.png -i runs/native-keys.mp4 \
  -map 0:v:0 -map 1:a:0 -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a copy \
  -shortest -movflags +faststart runs/studio-keys.mp4
```

The audio track comes from the same Blind Keys episode. It contains synthesized contact tones when the recording includes the audio channel. For silent tasks, omit the second input and both `-map` options.
