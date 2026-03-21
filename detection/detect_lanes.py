"""Lane detection using CLRerNet (Phase 1).

Step 2 in the pipeline:
- Run CLRerNet on undistorted frames.
- Convert model output to lane polylines in image coordinates.
- Classify lane color (yellow/white) and type (solid/dashed).

This script uses CLRerNet's official inference API:
- libs/api/inference.py::inference_one_image
- mmdet.apis.init_detector
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _load_clrernet(clrernet_root: Path, config_path: Path, checkpoint_path: Path, device: str):
    """Load CLRerNet model using its official API.

    CLRerNet repo structure is expected at clrernet_root.
    """
    sys.path.insert(0, str(clrernet_root))

    from mmdet.apis import init_detector  # type: ignore
    from libs.api.inference import inference_one_image  # type: ignore

    model = init_detector(str(config_path), str(checkpoint_path), device=device)
    return model, inference_one_image


def classify_lane_color(frame_bgr: np.ndarray, points):
    """Classify a lane as yellow/white by sampling pixels near lane points.

    Simple heuristic:
    - Convert sampled pixels to HSV.
    - Yellow: H in [15, 45], S high, V high.
    - White: low saturation, high value.
    """
    if frame_bgr is None or len(points) == 0:
        return "white"

    h, w = frame_bgr.shape[:2]
    samples = []
    for (x, y) in points[:: max(1, len(points) // 20)]:
        xi = int(np.clip(x, 0, w - 1))
        yi = int(np.clip(y, 0, h - 1))
        samples.append(frame_bgr[yi, xi])

    if not samples:
        return "white"

    hsv = cv2.cvtColor(np.array(samples, dtype=np.uint8)[None, :, :], cv2.COLOR_BGR2HSV)[0]
    h_vals = hsv[:, 0]
    s_vals = hsv[:, 1]
    v_vals = hsv[:, 2]

    yellow_mask = (h_vals >= 15) & (h_vals <= 45) & (s_vals >= 80) & (v_vals >= 80)
    white_mask = (s_vals <= 40) & (v_vals >= 180)

    if yellow_mask.mean() >= white_mask.mean():
        return "yellow"
    return "white"


def classify_lane_type(points):
    """Classify a lane as solid/dashed using gap analysis.

    Heuristic:
    - Compute distances between consecutive points.
    - If large gaps appear frequently, mark as dashed.
    """
    if len(points) < 3:
        return "solid"

    diffs = np.diff(np.array(points, dtype=np.float32), axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    median = np.median(dists)
    if median <= 0:
        return "solid"

    large_gaps = (dists > 2.5 * median).mean()
    return "dashed" if large_gaps > 0.25 else "solid"


def run_clrernet_on_frame(frame_path: Path, model, inference_one_image):
    """Run CLRerNet inference and return lane polylines.

    Returns:
    - list of lanes, each lane is a list of (x, y) points in image coordinates.
    """
    _, preds = inference_one_image(model, str(frame_path))
    # preds is a list of lane polylines (list of points)
    lanes = []
    for lane in preds:
        lane_points = [(float(x), float(y)) for x, y in lane]
        lanes.append(lane_points)
    return lanes


def main():
    parser = argparse.ArgumentParser(description="Run CLRerNet lane detection on frames.")
    parser.add_argument("--frames_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)

    parser.add_argument("--clrernet_root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("weights/clrernet_culane_dla34_ema.pth"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, inference_one_image = _load_clrernet(
        args.clrernet_root, args.config, args.checkpoint, args.device
    )

    for frame_path in sorted(args.frames_dir.glob("*.png")):
        frame_bgr = cv2.imread(str(frame_path))
        lanes = run_clrernet_on_frame(frame_path, model, inference_one_image)

        lane_records = []
        for lane_points in lanes:
            lane_records.append(
                {
                    "points": lane_points,
                    "color": classify_lane_color(frame_bgr, lane_points),
                    "type": classify_lane_type(lane_points),
                }
            )

        out_path = args.out_dir / f"{frame_path.stem}_lanes.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(lane_records, f, indent=2)


if __name__ == "__main__":
    main()
