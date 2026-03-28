"""
build_scene_json.py — merges detections + lanes + environment into per-frame JSONs.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import cv2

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


def detect_env(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    std = float(gray.std())
    return {
        "is_foggy":   bool(brightness > 140 and std < 35),
        "is_dark":    bool(brightness < 60),
        "brightness": brightness,
        "contrast":   std,
        "lane_conf":  1.0,
    }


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


def classify_tl_color(frame, bbox_xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(*bbox_xyxy, w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "unknown"

    v = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
    third = max(1, v.shape[0] // 3)
    tops = [
        float(v[:third].mean()),
        float(v[third:2 * third].mean()),
        float(v[2 * third:].mean()),
    ]
    best = tops.index(max(tops))
    return "unknown" if max(tops) < 30 else ["red", "yellow", "green"][best]


def classify_render_kind(det):
    cls = det["cls_name"]
    if cls in {"car", "truck", "bus", "motorcycle", "bicycle"}:
        return "vehicle"
    if cls == "person":
        return "person"
    if cls == "traffic light":
        return "traffic light"
    if cls == "stop sign":
        return "stop sign"
    return cls


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    scene_dir = out_dir / "scene_frames"
    scene_dir.mkdir(parents=True, exist_ok=True)

    with open(args.det_json) as f:
        det_payload = json.load(f)
    with open(args.lane_json) as f:
        lane_payload = json.load(f)

    info = det_payload["video_info"]
    fps = info["fps"]
    width = info["width"]
    height = info["height"]

    lane_map = {fr["frame_idx"]: fr for fr in lane_payload["frames"]}

    cap = cv2.VideoCapture(args.video)
    vframes = {}
    ok, i = True, 0
    while ok:
        ok, frame = cap.read()
        if ok:
            vframes[i] = frame
        i += 1
    cap.release()

    summary = []
    for frame in det_payload["frames"]:
        fidx = frame["frame_idx"]
        lane_frame = lane_map.get(fidx, {})
        lanes = lane_frame.get("lanes", [])
        src = vframes.get(fidx)

        default_env = {
            "is_foggy": False,
            "is_dark": False,
            "brightness": 128.0,
            "contrast": 50.0,
            "lane_conf": 1.0,
        }

        if lane_frame.get("condition") is not None:
            env = {
                "is_foggy": bool(lane_frame["condition"].get("is_foggy", False)),
                "is_dark": bool(lane_frame["condition"].get("is_dark", False)),
                "brightness": float(lane_frame["condition"].get("brightness", 128.0)),
                "contrast": float(lane_frame["condition"].get("contrast", 50.0)),
                "lane_conf": 1.0,
            }
        elif src is not None:
            env = detect_env(src)
        else:
            env = default_env.copy()

        if lanes:
            confs = [float(l.get("confidence", 1.0)) for l in lanes if l.get("confidence") is not None]
            env["lane_conf"] = float(sum(confs) / max(len(confs), 1)) if confs else 1.0
        else:
            env["lane_conf"] = 0.0

        objects = []
        for det in frame["detections"]:
            if det["confidence"] < args.min_conf:
                continue

            obj = detection_to_world(det, width, height)
            obj["render_kind"] = classify_render_kind(det)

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

        objects.sort(
            key=lambda o: (
                o.get("track_id") or 1e9,
                o["position_world"][1],
                o["position_world"][0],
            )
        )

        scene = SceneFrame(
            frame_idx=fidx,
            timestamp_sec=fidx / max(fps, 1e-6),
            image_width=width,
            image_height=height,
            objects=objects,
            lanes=lanes,
        )

        sd = scene.to_dict()
        sd["environment"] = env
        sd["lane_backend"] = lane_frame.get("backend", lane_payload.get("backend", "unknown"))
        sd["lane_debug"] = lane_frame.get("debug", {})

        path = scene_dir / f"frame_{fidx:06d}.json"
        with open(path, "w") as f:
            json.dump(sd, f, indent=2)

        summary.append({"frame_idx": fidx, "path": str(path)})

    with open(out_dir / "scene_index.json", "w") as f:
        json.dump({"video": args.video, "frames": summary}, f, indent=2)

    print(f"Scene frames → {scene_dir}  ({len(summary)} files)")


if __name__ == "__main__":
    main()