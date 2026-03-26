from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import cv2
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from common.video_utils import open_video, get_video_info, iter_frames


VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
YOLO_KEEP = VEHICLE_CLASSES | {"person"}

PROMPT_CLASSES = ["traffic light", "stop sign"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--yolo_model", default="yolo11x.pt")
    p.add_argument("--gdino_model", default="IDEA-Research/grounding-dino-base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_frames", type=int, default=-1)

    p.add_argument("--yolo_conf", type=float, default=0.12)
    p.add_argument("--person_conf", type=float, default=0.10)
    p.add_argument("--gdino_threshold", type=float, default=0.22)

    p.add_argument("--use_tracking", action="store_true")
    p.add_argument("--tracker", default="bytetrack.yaml")
    return p.parse_args()


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


def nms_by_class(dets: List[Dict[str, Any]], iou_thr: float = 0.45) -> List[Dict[str, Any]]:
    out = []
    classes = sorted(set(d["cls_name"] for d in dets))
    for cls_name in classes:
        cls_dets = [d for d in dets if d["cls_name"] == cls_name]
        cls_dets.sort(key=lambda d: d["confidence"], reverse=True)

        kept = []
        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)
            cls_dets = [
                d for d in cls_dets
                if iou_xyxy(best["bbox_xyxy"], d["bbox_xyxy"]) < iou_thr
            ]
        out.extend(kept)
    return out


def dedupe_cross_model(
    base: List[Dict[str, Any]],
    extra: List[Dict[str, Any]],
    iou_thr: float = 0.40
) -> List[Dict[str, Any]]:
    merged = list(base)
    for e in extra:
        duplicate = False
        for b in merged:
            if b["cls_name"] == e["cls_name"] and iou_xyxy(b["bbox_xyxy"], e["bbox_xyxy"]) >= iou_thr:
                if e["confidence"] > b["confidence"]:
                    b.update(e)
                duplicate = True
                break
        if not duplicate:
            merged.append(e)
    return merged


def draw_detections(frame, detections: List[Dict[str, Any]]):
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
        label = f'{det["cls_name"]} {det["confidence"]:.2f}'
        if det.get("track_id") is not None:
            label = f'{det["cls_name"]} #{det["track_id"]} {det["confidence"]:.2f}'
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return out


class YoloVehicleAndPersonDetector:
    def __init__(self, model_name: str, conf: float, person_conf: float, device: str, use_tracking: bool, tracker: str):
        self.model = YOLO(model_name)
        self.conf = conf
        self.person_conf = person_conf
        self.device = device
        self.use_tracking = use_tracking
        self.tracker = tracker

    def infer(self, frame, frame_idx: int) -> List[Dict[str, Any]]:
        if self.use_tracking:
            results = self.model.track(
                source=frame,
                conf=min(self.conf, self.person_conf),
                device=self.device,
                tracker=self.tracker,
                persist=True,
                verbose=False,
            )
        else:
            results = self.model.predict(
                source=frame,
                conf=min(self.conf, self.person_conf),
                device=self.device,
                verbose=False,
            )

        dets = []
        for r in results:
            if r.boxes is None:
                continue
            names = r.names
            for box in r.boxes:
                cls_id = int(box.cls.item())
                cls_name = names[cls_id]
                if cls_name not in YOLO_KEEP:
                    continue

                conf = float(box.conf.item())
                if cls_name == "person" and conf < self.person_conf:
                    continue
                if cls_name != "person" and conf < self.conf:
                    continue

                track_id = None
                if hasattr(box, "id") and box.id is not None:
                    try:
                        track_id = int(box.id.item())
                    except Exception:
                        track_id = None

                dets.append({
                    "frame_idx": frame_idx,
                    "track_id": track_id,
                    "cls_name": cls_name,
                    "confidence": conf,
                    "bbox_xyxy": [float(v) for v in box.xyxy[0].tolist()],
                    "source_model": "yolo11x",
                })
        return dets


class GroundingDinoSignSignalDetector:
    def __init__(self, model_name: str, device: str, threshold: float):
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(self.device)
        self.threshold = threshold
        self.text_labels = PROMPT_CLASSES

    def infer(self, frame_bgr, frame_idx: int) -> List[Dict[str, Any]]:
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)

        inputs = self.processor(
            images=image_pil,
            text=self.text_labels,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            threshold=self.threshold,
            target_sizes=[(image_pil.height, image_pil.width)],
            text_labels=self.text_labels,
        )

        dets = []
        result = results[0]

        boxes = result["boxes"].cpu().tolist() if len(result["boxes"]) else []
        scores = result["scores"].cpu().tolist() if len(result["scores"]) else []
        labels = result["text_labels"] if "text_labels" in result else []

        for box, score, label in zip(boxes, scores, labels):
            label = str(label).strip().lower()

            if "traffic light" in label:
                cls_name = "traffic light"
            elif "stop sign" in label or label == "stop":
                cls_name = "stop sign"
            else:
                continue

            x1, y1, x2, y2 = box
            dets.append({
                "frame_idx": frame_idx,
                "track_id": None,
                "cls_name": cls_name,
                "confidence": float(score),
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "source_model": "grounding_dino",
            })

        return dets


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_video(args.video)
    info = get_video_info(cap)

    yolo_det = YoloVehicleAndPersonDetector(
        model_name=args.yolo_model,
        conf=args.yolo_conf,
        person_conf=args.person_conf,
        device=args.device,
        use_tracking=args.use_tracking,
        tracker=args.tracker,
    )

    gdino_det = GroundingDinoSignSignalDetector(
        model_name=args.gdino_model,
        device=args.device,
        threshold=args.gdino_threshold,
    )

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

        dets_yolo = yolo_det.infer(frame, frame_idx)
        dets_signals = gdino_det.infer(frame, frame_idx)

        merged = dedupe_cross_model(dets_yolo, dets_signals, iou_thr=0.35)
        merged = nms_by_class(merged, iou_thr=0.45)

        all_frames.append({
            "frame_idx": frame_idx,
            "detections": merged,
        })

        vis = draw_detections(frame, merged)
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