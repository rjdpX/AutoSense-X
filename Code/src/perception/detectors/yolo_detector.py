from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import cv2
from ultralytics import YOLO


VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
KEEP_CLASSES = VEHICLE_CLASSES | {"person", "traffic light", "stop sign"}


@dataclass
class Detection:
    frame_idx: int
    track_id: int | None
    cls_name: str
    confidence: float
    bbox_xyxy: list[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class YoloRoadDetector:
    def __init__(self, model_name: str = "yolo11x.pt", conf: float = 0.25, device: str = "cuda"):
        self.model = YOLO(model_name)
        self.conf = conf
        self.device = device

    def infer_frame(self, frame, frame_idx: int) -> List[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            device=self.device,
            verbose=False
        )
        dets: List[Detection] = []
        for r in results:
            names = r.names
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls.item())
                cls_name = names[cls_id]
                if cls_name not in KEEP_CLASSES:
                    continue
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf.item())
                dets.append(
                    Detection(
                        frame_idx=frame_idx,
                        track_id=None,
                        cls_name=cls_name,
                        confidence=conf,
                        bbox_xyxy=[float(v) for v in xyxy],
                    )
                )
        return dets


def draw_detections(frame, detections: List[Detection]):
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        label = f"{det.cls_name} {det.confidence:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out