from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scene.world_projection import detection_to_world
from scene.schema import SceneFrame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--det_json", required=True)
    p.add_argument("--lane_json", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--min_conf", type=float, default=0.10)
    return p.parse_args()


def load_video_frames(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(0, min(w - 1, int(x2)))
    y2 = max(0, min(h - 1, int(y2)))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def estimate_traffic_light_state(frame, bbox_xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(*bbox_xyxy, w, h)
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0, 70, 70), (10, 255, 255))
    red2 = cv2.inRange(hsv, (160, 70, 70), (179, 255, 255))
    red = cv2.bitwise_or(red1, red2)

    yellow = cv2.inRange(hsv, (15, 70, 70), (40, 255, 255))
    green = cv2.inRange(hsv, (40, 50, 50), (95, 255, 255))

    red_score = int(np.count_nonzero(red))
    yellow_score = int(np.count_nonzero(yellow))
    green_score = int(np.count_nonzero(green))

    scores = {"red": red_score, "yellow": yellow_score, "green": green_score}
    best_label = max(scores, key=scores.get)

    if scores[best_label] < 8:
        return "unknown"
    return best_label


def classify_object_type(det):
    cls_name = det["cls_name"]

    if cls_name in {"car", "truck", "bus", "motorcycle", "bicycle"}:
        return "vehicle"
    if cls_name == "person":
        return "person"
    if cls_name == "traffic light":
        return "traffic light"
    if cls_name == "stop sign":
        return "stop sign"
    return cls_name


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    scene_dir = out_dir / "scene_frames"
    scene_dir.mkdir(parents=True, exist_ok=True)

    with open(args.det_json, "r") as f:
        det_payload = json.load(f)
    with open(args.lane_json, "r") as f:
        lane_payload = json.load(f)

    info = det_payload["video_info"]
    fps = info["fps"]
    width = info["width"]
    height = info["height"]

    lane_map = {frame["frame_idx"]: frame["lanes"] for frame in lane_payload["frames"]}
    video_frames = load_video_frames(args.video)

    summary = []

    for frame in det_payload["frames"]:
        frame_idx = frame["frame_idx"]
        lanes = lane_map.get(frame_idx, [])
        source_frame = video_frames[frame_idx] if frame_idx < len(video_frames) else None

        rendered_objects = []
        for det in frame["detections"]:
            if det["confidence"] < args.min_conf:
                continue

            obj = detection_to_world(det, width, height)
            obj["render_kind"] = classify_object_type(det)

            if obj["render_kind"] == "traffic light" and source_frame is not None:
                obj["state"] = estimate_traffic_light_state(source_frame, obj["bbox_xyxy"])
            elif obj["render_kind"] == "stop sign":
                obj["state"] = "stop"
            else:
                obj["state"] = None

            rendered_objects.append(obj)

        rendered_objects.sort(
            key=lambda d: (
                d["render_kind"],
                d.get("track_id", 10**9) if d.get("track_id") is not None else 10**9,
                d["position_world"][1],
                d["position_world"][0],
            )
        )

        scene = SceneFrame(
            frame_idx=frame_idx,
            timestamp_sec=frame_idx / max(fps, 1e-6),
            image_width=width,
            image_height=height,
            objects=rendered_objects,
            lanes=lanes,
        )

        scene_path = scene_dir / f"frame_{frame_idx:06d}.json"
        with open(scene_path, "w") as f:
            json.dump(scene.to_dict(), f, indent=2)

        summary.append({"frame_idx": frame_idx, "path": str(scene_path)})

    with open(out_dir / "scene_index.json", "w") as f:
        json.dump({"video": args.video, "frames": summary}, f, indent=2)


if __name__ == "__main__":
    main()