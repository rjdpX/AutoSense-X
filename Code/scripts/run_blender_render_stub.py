# This is a stub Blender-side script.
# Usage pattern:
# blender -b your_scene.blend -P Code/scripts/run_blender_render_stub.py -- --scene_dir outputs/scene1_scene/scene_frames

import sys
from pathlib import Path

argv = sys.argv
if "--" in argv:
    argv = argv[argv.index("--") + 1:]
else:
    argv = []

scene_dir = None
for i, token in enumerate(argv):
    if token == "--scene_dir" and i + 1 < len(argv):
        scene_dir = Path(argv[i + 1])

if scene_dir is None:
    raise SystemExit("Pass --scene_dir /path/to/scene_frames")

files = sorted(scene_dir.glob("frame_*.json"))
print(f"Found {len(files)} scene frames in {scene_dir}")
print("Next step: load Blender assets and animate objects from these JSON files.")