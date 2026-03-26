"""
build_scene_json.py
Merges detection JSON + lane JSON into per-frame scene JSON files
used by the Blender renderer.

Usage (run from tesla_phase1_starter/):
  python Code/scripts/build_scene_json.py \
      --video    data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
      --det_json outputs/scene1_detection/detections.json \
      --lane_json outputs/scene1_lanes/lanes.json \
      --out_dir  outputs/scene1_scene
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import cv2
import numpy as np

from scene.world_projection import detection_to_world
from scene.schema import SceneFrame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",     required=True)
    p.add_argument("--det_json",  required=True)
    p.add_argument("--lane_json", required=True)
    p.add_argument("--out_dir",   required=True)
    p.add_argument("--min_conf",  type=float, default=0.10)
    return p.parse_args()


def clamp_box(x1,y1,x2,y2,w,h):
    x1=max(0,min(w-1,int(x1))); y1=max(0,min(h-1,int(y1)))
    x2=max(0,min(w-1,int(x2))); y2=max(0,min(h-1,int(y2)))
    if x2<=x1: x2=min(w-1,x1+1)
    if y2<=y1: y2=min(h-1,y1+1)
    return x1,y1,x2,y2


def classify_tl_color(frame, bbox_xyxy):
    """Fallback color classification for detections missing tl_color."""
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = clamp_box(*bbox_xyxy,w,h)
    crop = frame[y1:y2,x1:x2]
    if crop.size == 0: return "unknown"
    hsv   = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v     = hsv[:,:,2]
    third = max(1, v.shape[0]//3)
    tops  = [float(v[:third].mean()), float(v[third:2*third].mean()), float(v[2*third:].mean())]
    best  = tops.index(max(tops))
    if max(tops) < 30: return "unknown"
    return ["red","yellow","green"][best]


def classify_render_kind(det):
    cls = det["cls_name"]
    if cls in {"car","truck","bus","motorcycle","bicycle"}: return "vehicle"
    if cls == "person":        return "person"
    if cls == "traffic light": return "traffic light"
    if cls == "stop sign":     return "stop sign"
    return cls


def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    scene_dir = out_dir / "scene_frames"
    scene_dir.mkdir(parents=True, exist_ok=True)

    with open(args.det_json)  as f: det_payload  = json.load(f)
    with open(args.lane_json) as f: lane_payload = json.load(f)

    info   = det_payload["video_info"]
    fps    = info["fps"]; width = info["width"]; height = info["height"]

    lane_map = {fr["frame_idx"]: fr["lanes"] for fr in lane_payload["frames"]}

    # Load video frames for traffic light re-classification if needed
    cap = cv2.VideoCapture(args.video)
    vframes = {}
    ok, i = True, 0
    while ok:
        ok, frame = cap.read()
        if ok: vframes[i] = frame
        i += 1
    cap.release()

    summary = []

    for frame in det_payload["frames"]:
        fidx   = frame["frame_idx"]
        lanes  = lane_map.get(fidx, [])
        src    = vframes.get(fidx)

        objects = []
        for det in frame["detections"]:
            if det["confidence"] < args.min_conf:
                continue

            obj = detection_to_world(det, width, height)
            obj["render_kind"] = classify_render_kind(det)

            # Ensure traffic light color is set
            if obj["render_kind"] == "traffic light":
                color = det.get("tl_color") or "unknown"
                if color == "unknown" and src is not None:
                    color = classify_tl_color(src, obj["bbox_xyxy"])
                obj["state"] = color
            elif obj["render_kind"] == "stop sign":
                obj["state"] = "stop"
            else:
                obj["state"] = None

            objects.append(obj)

        # Sort: by track_id then depth then lateral
        objects.sort(key=lambda o: (
            o.get("track_id") or 1e9,
            o["position_world"][1],
            o["position_world"][0],
        ))

        scene = SceneFrame(
            frame_idx     = fidx,
            timestamp_sec = fidx / max(fps, 1e-6),
            image_width   = width,
            image_height  = height,
            objects       = objects,
            lanes         = lanes,
        )

        path = scene_dir / f"frame_{fidx:06d}.json"
        with open(path, "w") as f:
            json.dump(scene.to_dict(), f, indent=2)
        summary.append({"frame_idx": fidx, "path": str(path)})

    with open(out_dir / "scene_index.json", "w") as f:
        json.dump({"video": args.video, "frames": summary}, f, indent=2)

    print(f"Scene frames → {scene_dir}  ({len(summary)} files)")


if __name__ == "__main__":
    main()
