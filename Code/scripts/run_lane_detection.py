"""
run_lane_detection.py
Detects lane lines using classical HoughLinesP approach.
Outputs lanes.json + lane_debug.mp4.

Usage (run from tesla_phase1_starter/):
  python Code/scripts/run_lane_detection.py \
      --video  data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
      --out_dir outputs/scene1_lanes
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import cv2
from tqdm import tqdm

from common.video_utils import open_video, get_video_info, iter_frames
from perception.lanes.classical_lane_detector import ClassicalLaneDetector, draw_lanes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",      required=True)
    p.add_argument("--out_dir",    required=True)
    p.add_argument("--max_frames", type=int, default=-1)
    return p.parse_args()


def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap      = open_video(args.video)
    info     = get_video_info(cap)
    detector = ClassicalLaneDetector()

    writer = cv2.VideoWriter(
        str(out_dir / "lane_debug.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info["fps"],
        (info["width"], info["height"]),
    )

    all_frames = []
    total      = info["frame_count"] if args.max_frames < 0 \
                 else min(info["frame_count"], args.max_frames)

    for frame_idx, frame in tqdm(iter_frames(cap), total=total, desc="Lanes"):
        if args.max_frames >= 0 and frame_idx >= args.max_frames:
            break

        lanes = detector.detect(frame)
        all_frames.append({
            "frame_idx": frame_idx,
            "lanes":     [l.to_dict() for l in lanes],
        })

        vis = draw_lanes(frame, lanes)
        writer.write(vis)

    writer.release()
    cap.release()

    with open(out_dir / "lanes.json", "w") as f:
        json.dump({"video": args.video, "video_info": info,
                   "frames": all_frames}, f, indent=2)

    print(f"Lanes saved → {out_dir / 'lanes.json'}")
    print(f"Debug video → {out_dir / 'lane_debug.mp4'}")


if __name__ == "__main__":
    main()
