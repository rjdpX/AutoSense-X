from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm

from common.video_utils import open_video, get_video_info, iter_frames
from perception.lanes.classical_lane_detector import ClassicalLaneDetector, draw_lanes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_frames", type=int, default=-1)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_video(args.video)
    info = get_video_info(cap)
    detector = ClassicalLaneDetector()

    writer = cv2.VideoWriter(
        str(out_dir / "lane_debug.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info["fps"],
        (info["width"], info["height"]),
    )

    all_frames = []
    total = info["frame_count"] if args.max_frames < 0 else min(info["frame_count"], args.max_frames)

    for frame_idx, frame in tqdm(iter_frames(cap), total=total):
        if args.max_frames >= 0 and frame_idx >= args.max_frames:
            break

        lanes = detector.detect(frame)
        all_frames.append({
            "frame_idx": frame_idx,
            "lanes": [lane.to_dict() for lane in lanes],
        })

        vis = draw_lanes(frame, lanes)
        writer.write(vis)

    writer.release()
    cap.release()

    payload = {
        "video": args.video,
        "video_info": info,
        "frames": all_frames,
    }

    with open(out_dir / "lanes.json", "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()