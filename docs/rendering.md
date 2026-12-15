# Rendering recorded episodes

Each task guide opens with a Blender Cycles still from a solved episode. The camera, surface materials, small edge bevels and lighting are for presentation. MuJoCo determines the motion and contacts. The policy receives its overhead MuJoCo view with `--rgb`. It never receives the Blender image or the wider robot shot.

The [native replay command](evaluation.md#replay-video) produces a video directly from MuJoCo and requires OpenGL. The optional exporter below runs headlessly and checks the recorded actions, final metrics and scene hash before it writes a file. Use the same checkout that recorded the episode. Version 0.4.0 changed the scene geometry and lighting. For runs from an older checkout, use that revision for exact replay.

## Example videos

The [Linked Mazes](../tasks/linked_mazes/replay.mp4), [Marble Maze](../tasks/marble_maze/replay.mp4) and [Blind Keys](../tasks/blind_keys/replay.mp4) videos pair a studio shot with the synchronized overhead observation. Each contains one solved smoke episode. The maze controllers have access to the maps. The Blind Keys controller probes all six keys before playing the answer.

All MP4s play at 25 frames per second. The close-ups in Linked Mazes and Blind Keys use every second recorded pose, held for two frames. The G1 tray view and all three overhead feeds use the full recorded frame rate. The studio camera can hide a wall behind the wrist, so use the overhead feed to follow the pins.

## Reproduce the task images

Run from the repository root with the package installed and Blender 5.2 on your path. These commands create three smoke runs. Choose unused output paths when repeating them.

```bash
reasoning-bench run --task linked-mazes --robot g1 --policy oracle --out runs/linked
reasoning-bench run --task marble-maze --robot g1 --policy oracle --out runs/marble
reasoning-bench run --task blind-keys --robot panda --policy sense --sensors both --out runs/keys

python tools/export_studio.py runs/linked --case lm-0000-A --out runs/linked.json
python tools/export_studio.py runs/marble --case mm-0000-A --out runs/marble.json
python tools/export_studio.py runs/keys --case bk-0000-A --out runs/keys.json

blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/linked.json --frame 50 --width 1440 --samples 48 --out runs/linked.png
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/marble.json --frame 50 --width 1440 --samples 48 --out runs/marble.png
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/keys.json --frame 10 --width 1440 --samples 48 --out runs/keys.png
```

[Export](../tools/export_studio.py) stores world poses in metres and unit quaternions, plus mesh geometry and key contacts. [Render](../tools/render_studio.py) uses a separate close-up camera for each task. The contact lamp on Blind Keys follows the recorded collision. The G1 head contains a decorative sensor enclosure. Use `--no-housing` to expose the original opening. The enclosure produces no sensor data.

## Render a sequence

The example uses a CPU. Add `--device METAL`, `--device CUDA` or another supported Cycles device to accelerate rendering. FFmpeg encodes the numbered PNG frames at 25 frames per second.

```bash
blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
  runs/keys.json --frame all --width 960 --samples 16 --out runs/key-frames
reasoning-bench replay runs/keys --case bk-0000-A --video runs/native-keys.mp4
ffmpeg -n -framerate 25 -i runs/key-frames/%04d.png -i runs/native-keys.mp4 \
  -map 0:v:0 -map 1:a:0 -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a copy \
  -shortest -movflags +faststart runs/studio-keys.mp4
```

The audio track comes from the same Blind Keys episode. It contains synthesized contact tones when the recording includes the audio channel. For silent tasks, omit the second input and both `-map` options.
