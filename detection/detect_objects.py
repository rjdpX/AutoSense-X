"""Object detection and tracking with YOLOv11x + BoT-SORT.

Step 3 in the pipeline:
- Run YOLOv11x on undistorted frames.
- Filter by relevant classes (vehicles, pedestrians, traffic lights, stop signs).
- Track vehicles/pedestrians for stable IDs across frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Vehicle classes from COCO for convenience.
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
PEDESTRIAN_CLASS_ID = 0
TRAFFIC_LIGHT_CLASS_ID = 9
STOP_SIGN_CLASS_ID = 11


def run_yolo_with_tracking(frame_path: Path, weights_path: Path):
    """Run YOLOv11x + BoT-SORT on a single frame.

    Placeholder: integrate ultralytics YOLO here.
    Return a list of detections with class, bbox, track_id.
    """
    # TODO: integrate ultralytics YOLO model using weights_path.
    return []


def main():
    parser = argparse.ArgumentParser(description="Run object detection + tracking.")
    parser.add_argument("--frames_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11x.pt"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in sorted(args.frames_dir.glob("*.png")):
        detections = run_yolo_with_tracking(frame_path, args.weights)

        vehicles = []
        pedestrians = []
        traffic_lights = []
        stop_signs = []

        for det in detections:
            if det["class_id"] in VEHICLE_CLASS_IDS:
                vehicles.append(det)
            elif det["class_id"] == PEDESTRIAN_CLASS_ID:
                pedestrians.append(det)
            elif det["class_id"] == TRAFFIC_LIGHT_CLASS_ID:
                traffic_lights.append(det)
            elif det["class_id"] == STOP_SIGN_CLASS_ID:
                stop_signs.append(det)

        out_path = args.out_dir / f"{frame_path.stem}_objects.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "vehicles": vehicles,
                    "pedestrians": pedestrians,
                    "traffic_lights": traffic_lights,
                    "stop_signs": stop_signs,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
