from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO

from common.video_utils import open_video, get_video_info, iter_frames


VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
KEEP_CLASSES = VEHICLE_CLASSES | {"person", "traffic light", "stop sign"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--model", default="yolo11x.pt")
    p.add_argument("--conf", type=float, default=0.10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_frames", type=int, default=-1)
    p.add_argument("--tracker", default="bytetrack.yaml")
    return p.parse_args()


def draw_label(frame, x1, y1, text):
    cv2.putText(
        frame,
        text,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_video(args.video)
    info = get_video_info(cap)

    model = YOLO(args.model)

    writer = cv2.VideoWriter(
        str(out_dir / "detection_overlay.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info["fps"],
        (info["width"], info["height"]),
    )

    all_frames = []
    total = info["frame_count"] if args.max_frames < 0 else min(info["frame_count"], args.max_frames)

    for frame_idx, frame in tqdm(iter_frames(cap), total=total):
        if args.max_frames >= 0 and frame_idx >= args.max_frames:
            break

        results = model.track(
            source=frame,
            conf=args.conf,
            device=args.device,
            tracker=args.tracker,
            persist=True,
            verbose=False,
        )

        dets = []
        vis = frame.copy()

        for r in results:
            if r.boxes is None:
                continue

            names = r.names
            for box in r.boxes:
                cls_id = int(box.cls.item())
                cls_name = names[cls_id]
                if cls_name not in KEEP_CLASSES:
                    continue

                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf.item())
                track_id = None
                if box.id is not None:
                    try:
                        track_id = int(box.id.item())
                    except Exception:
                        track_id = None

                dets.append({
                    "frame_idx": frame_idx,
                    "track_id": track_id,
                    "cls_name": cls_name,
                    "confidence": conf,
                    "bbox_xyxy": xyxy,
                })

                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{cls_name} {conf:.2f}"
                if track_id is not None:
                    label = f"{cls_name} #{track_id} {conf:.2f}"
                draw_label(vis, x1, y1, label)

        all_frames.append({
            "frame_idx": frame_idx,
            "detections": dets,
        })
        writer.write(vis)

    writer.release()
    cap.release()

    payload = {
        "video": args.video,
        "video_info": info,
        "frames": all_frames,
    }

    with open(out_dir / "detections.json", "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()