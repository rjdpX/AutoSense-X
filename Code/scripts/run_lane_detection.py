# """
# run_lane_detection.py
# Detects lane lines using classical HoughLinesP approach.
# Outputs lanes.json + lane_debug.mp4.

# Usage (run from tesla_phase1_starter/):
#   python Code/scripts/run_lane_detection.py \
#       --video  data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
#       --out_dir outputs/scene1_lanes
# """
# from __future__ import annotations
# import sys
# from pathlib import Path
# sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# import argparse
# import json
# import cv2
# from tqdm import tqdm

# from common.video_utils import open_video, get_video_info, iter_frames
# from perception.lanes.classical_lane_detector import ClassicalLaneDetector, draw_lanes


# def parse_args():
#     p = argparse.ArgumentParser()
#     p.add_argument("--video",      required=True)
#     p.add_argument("--out_dir",    required=True)
#     p.add_argument("--max_frames", type=int, default=-1)
#     return p.parse_args()


# def main():
#     args    = parse_args()
#     out_dir = Path(args.out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     cap      = open_video(args.video)
#     info     = get_video_info(cap)
#     detector = ClassicalLaneDetector()

#     writer = cv2.VideoWriter(
#         str(out_dir / "lane_debug.mp4"),
#         cv2.VideoWriter_fourcc(*"mp4v"),
#         info["fps"],
#         (info["width"], info["height"]),
#     )

#     all_frames = []
#     total      = info["frame_count"] if args.max_frames < 0 \
#                  else min(info["frame_count"], args.max_frames)

#     for frame_idx, frame in tqdm(iter_frames(cap), total=total, desc="Lanes"):
#         if args.max_frames >= 0 and frame_idx >= args.max_frames:
#             break

#         lanes = detector.detect(frame)
#         all_frames.append({
#             "frame_idx": frame_idx,
#             "lanes":     [l.to_dict() for l in lanes],
#         })

#         vis = draw_lanes(frame, lanes)
#         writer.write(vis)

#     writer.release()
#     cap.release()

#     with open(out_dir / "lanes.json", "w") as f:
#         json.dump({"video": args.video, "video_info": info,
#                    "frames": all_frames}, f, indent=2)

#     print(f"Lanes saved → {out_dir / 'lanes.json'}")
#     print(f"Debug video → {out_dir / 'lane_debug.mp4'}")


# if __name__ == "__main__":
#     main()


"""
run_lane_detection.py
Unified lane detection runner.

Supports:
  - classical backend
  - hybridnets backend

Outputs:
  - lanes.json
  - lane_debug.mp4

Usage:
  python Code/scripts/run_lane_detection.py \
      --video data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
      --out_dir outputs/scene1_lanes \
      --backend classical

  python Code/scripts/run_lane_detection.py \
      --video data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
      --out_dir outputs/scene1_lanes \
      --backend hybridnets \
      --hybridnets_root external/HybridNets \
      --weights external/HybridNets/weights/hybridnets.pth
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
from perception.lanes.lane_postprocess import draw_lanes

# Keep compatibility with your current classical detector module
from perception.lanes.classical_lane_detector import ClassicalLaneDetector
from perception.lanes.hybridnets_lane_detector import HybridNetsLaneDetector


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_frames", type=int, default=-1)

    p.add_argument(
        "--backend",
        default="classical",
        choices=["classical", "hybridnets"],
        help="Lane detector backend to use."
    )

    # HybridNets-specific args
    p.add_argument("--hybridnets_root", default="external/HybridNets")
    p.add_argument("--weights", default="external/HybridNets/weights/hybridnets.pth")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--input_size", type=int, default=640)
    p.add_argument("--lane_threshold", type=float, default=0.35)
    p.add_argument("--conf_threshold", type=float, default=0.25)
    p.add_argument("--compound_coef", type=int, default=3)

    return p.parse_args()


def build_detector(args):
    if args.backend == "classical":
        return ClassicalLaneDetector()

    if args.backend == "hybridnets":
        return HybridNetsLaneDetector(
            hybridnets_root=args.hybridnets_root,
            weights_path=args.weights,
            device=args.device,
            input_size=args.input_size,
            lane_threshold=args.lane_threshold,
            conf_threshold=args.conf_threshold,
            compound_coef=args.compound_coef,
        )

    raise ValueError(f"Unknown backend: {args.backend}")


def normalize_detection_output(result):
    """
    Makes both classical and hybridnets outputs look the same.

    Classical detector currently returns List[LaneLine]
    HybridNets detector returns LaneDetectionResult
    """
    if hasattr(result, "lanes"):
        lanes = result.lanes
        condition = None if getattr(result, "condition", None) is None else result.condition.to_dict()
        debug = getattr(result, "debug", {}) or {}
    else:
        lanes = result
        condition = None
        debug = {}

    return lanes, condition, debug


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_video(args.video)
    info = get_video_info(cap)
    detector = build_detector(args)

    writer = cv2.VideoWriter(
        str(out_dir / "lane_debug.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info["fps"],
        (info["width"], info["height"]),
    )

    all_frames = []
    total = info["frame_count"] if args.max_frames < 0 else min(info["frame_count"], args.max_frames)

    for frame_idx, frame in tqdm(iter_frames(cap), total=total, desc=f"Lanes ({args.backend})"):
        if args.max_frames >= 0 and frame_idx >= args.max_frames:
            break

        raw_result = detector.detect(frame)
        lanes, condition, debug = normalize_detection_output(raw_result)

        all_frames.append({
            "frame_idx": frame_idx,
            "condition": condition,
            "backend": args.backend,
            "lanes": [l.to_dict() for l in lanes],
            "debug": debug,
        })

        vis = draw_lanes(frame, lanes)
        writer.write(vis)

    writer.release()
    cap.release()

    payload = {
        "video": args.video,
        "video_info": info,
        "backend": args.backend,
        "frames": all_frames,
    }

    with open(out_dir / "lanes.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Lanes saved -> {out_dir / 'lanes.json'}")
    print(f"Debug video -> {out_dir / 'lane_debug.mp4'}")


if __name__ == "__main__":
    main()