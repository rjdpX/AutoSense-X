"""Aggregate lane/object/depth outputs into per-frame scene JSON.

Step 5 in the pipeline:
- Read lane outputs, object detections, and depth maps.
- Convert 2D detections to 3D positions using camera intrinsics.
- Write a simple JSON per frame (input to Blender).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bbox_to_3d(bbox_xyxy, depth_map, K):
    """Convert a 2D bbox to a 3D point (X, Y, Z) in camera coordinates."""
    cx = (bbox_xyxy[0] + bbox_xyxy[2]) / 2
    cy = (bbox_xyxy[1] + bbox_xyxy[3]) / 2
    Z = float(np.median(depth_map[int(bbox_xyxy[1]) : int(bbox_xyxy[3]), int(bbox_xyxy[0]) : int(bbox_xyxy[2])]))
    X = (cx - K[0, 2]) * Z / K[0, 0]
    Y = (cy - K[1, 2]) * Z / K[1, 1]
    return [X, Y, Z]


def main():
    parser = argparse.ArgumentParser(description="Export per-frame scene JSON.")
    parser.add_argument("--lanes_dir", type=Path, required=True)
    parser.add_argument("--objects_dir", type=Path, required=True)
    parser.add_argument("--depth_dir", type=Path, required=True)
    parser.add_argument("--k_path", type=Path, default=Path("camera_K.npy"))
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    K = np.load(args.k_path)

    lane_files = sorted(args.lanes_dir.glob("*_lanes.json"))
    for lane_file in lane_files:
        frame_stem = lane_file.stem.replace("_lanes", "")
        objects_file = args.objects_dir / f"{frame_stem}_objects.json"
        depth_file = args.depth_dir / f"{frame_stem}_depth.npy"

        if not (objects_file.exists() and depth_file.exists()):
            continue

        lanes = json.loads(lane_file.read_text(encoding="utf-8"))
        objects = json.loads(objects_file.read_text(encoding="utf-8"))
        depth_map = np.load(depth_file)

        vehicles = [
            {
                "track_id": det.get("track_id"),
                "pos_3d": bbox_to_3d(det["bbox_xyxy"], depth_map, K),
            }
            for det in objects.get("vehicles", [])
        ]
        pedestrians = [
            {
                "track_id": det.get("track_id"),
                "pos_3d": bbox_to_3d(det["bbox_xyxy"], depth_map, K),
            }
            for det in objects.get("pedestrians", [])
        ]
        traffic_lights = [
            {
                "pos_3d": bbox_to_3d(det["bbox_xyxy"], depth_map, K),
                "state": det.get("state", "unknown"),
            }
            for det in objects.get("traffic_lights", [])
        ]
        stop_signs = [
            {
                "pos_3d": bbox_to_3d(det["bbox_xyxy"], depth_map, K),
            }
            for det in objects.get("stop_signs", [])
        ]

        frame_id = int(frame_stem.split("_")[-1])
        out = {
            "frame_id": frame_id,
            "lanes": lanes,
            "vehicles": vehicles,
            "pedestrians": pedestrians,
            "traffic_lights": traffic_lights,
            "stop_signs": stop_signs,
        }

        out_path = args.out_dir / f"{frame_stem}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
