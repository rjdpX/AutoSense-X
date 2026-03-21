"""Blender scene assembly for EinsteinVision Phase 1.

Step 6 in the pipeline:
- Read per-frame JSON from scene_data/.
- Place assets for lanes, vehicles, pedestrians, traffic lights, stop signs.
- Render frames to PNG for later video assembly.

GLTF assets are used for model loading, per project requirement.
"""

# NOTE: Run this script inside Blender:
# blender --background --python blender/render_scene.py -- --scene_dir scene_data/seq01

import argparse
import json
from pathlib import Path

import bpy

from asset_utils import clear_collection, import_gltf
from lane_mesh import create_lane_ribbon


ASSET_PATHS = {
    "vehicle": "assets/vehicle.gltf",
    "pedestrian": "assets/pedestrian.gltf",
    "traffic_light": "assets/traffic_light.gltf",
    "stop_sign": "assets/stop_sign.gltf",
    "ego_car": "assets/ego_car.gltf",
}


def load_frame_json(frame_path: Path):
    with frame_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def setup_scene():
    """One-time scene setup."""
    # TODO: set camera intrinsics using camera_K.npy
    # TODO: set render engine and output settings
    # TODO: import a ground plane / road texture
    pass


def _import_single_asset(asset_path: str):
    """Import a GLTF asset and return its root object if possible."""
    imported = import_gltf(asset_path)
    if not imported:
        return None
    return imported[0]


def place_objects(frame_data):
    """Place all detected assets into the scene for a single frame."""
    # Lanes
    for idx, lane in enumerate(frame_data.get("lanes", [])):
        points = [(x, y, 0.0) for (x, y) in lane["points"]]
        create_lane_ribbon(f"lane_{idx}", points)

    # Vehicles
    for det in frame_data.get("vehicles", []):
        obj = _import_single_asset(ASSET_PATHS["vehicle"])
        if obj:
            obj.location = det["pos_3d"]

    # Pedestrians
    for det in frame_data.get("pedestrians", []):
        obj = _import_single_asset(ASSET_PATHS["pedestrian"])
        if obj:
            obj.location = det["pos_3d"]

    # Traffic lights
    for det in frame_data.get("traffic_lights", []):
        obj = _import_single_asset(ASSET_PATHS["traffic_light"])
        if obj:
            obj.location = det["pos_3d"]
        # TODO: set material emission color by det["state"]

    # Stop signs
    for det in frame_data.get("stop_signs", []):
        obj = _import_single_asset(ASSET_PATHS["stop_sign"])
        if obj:
            obj.location = det["pos_3d"]


def render_frames(scene_dir: Path, output_dir: Path):
    """Render all frames in a sequence."""
    setup_scene()
    output_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in sorted(scene_dir.glob("frame_*.json")):
        frame_data = load_frame_json(frame_path)
        clear_collection("Objects")
        place_objects(frame_data)

        frame_id = frame_data["frame_id"]
        bpy.context.scene.render.filepath = str(output_dir / f"frame_{frame_id:04d}.png")
        bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/frames"))
    args = parser.parse_args()

    render_frames(args.scene_dir, args.output_dir)


if __name__ == "__main__":
    main()
