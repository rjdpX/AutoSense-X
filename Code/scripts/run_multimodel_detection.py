"""
run_multimodel_detection.py
Best detection approach combining:
  - YOLOv11x  → vehicles, pedestrians (high accuracy)
  - Grounding DINO → traffic lights, stop signs (zero-shot, better sign detection)
  - HSV brightness thresholding → traffic light color classification

Based on approach from group 26 (YOLOv8 + DINO) and group 15/aabha papers.

Usage (run from tesla_phase1_starter/):
  python Code/scripts/run_multimodel_detection.py \
      --video   data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
      --out_dir outputs/scene1_detection
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import cv2
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from common.video_utils import open_video, get_video_info, iter_frames

# ── Classes ───────────────────────────────────────────────────────────────────
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
YOLO_KEEP       = VEHICLE_CLASSES | {"person"}
GDINO_PROMPTS   = ["traffic light", "stop sign"]

# ── Args ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",           required=True)
    p.add_argument("--out_dir",         required=True)
    p.add_argument("--yolo_model",      default="yolo11x.pt")
    p.add_argument("--gdino_model",     default="IDEA-Research/grounding-dino-base")
    p.add_argument("--device",          default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--yolo_conf",       type=float, default=0.12)
    p.add_argument("--person_conf",     type=float, default=0.10)
    p.add_argument("--gdino_threshold", type=float, default=0.22)
    p.add_argument("--max_frames",      type=int,   default=-1)
    return p.parse_args()

# ── IoU / NMS ─────────────────────────────────────────────────────────────────
def iou_xyxy(a, b) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-6)

def nms_by_class(dets, iou_thr=0.45):
    out = []
    for cls in sorted(set(d["cls_name"] for d in dets)):
        cd = sorted([d for d in dets if d["cls_name"]==cls],
                    key=lambda d: d["confidence"], reverse=True)
        kept = []
        while cd:
            best = cd.pop(0); kept.append(best)
            cd = [d for d in cd if iou_xyxy(best["bbox_xyxy"], d["bbox_xyxy"]) < iou_thr]
        out.extend(kept)
    return out

def dedupe_cross(base, extra, iou_thr=0.40):
    merged = list(base)
    for e in extra:
        dup = False
        for b in merged:
            if b["cls_name"]==e["cls_name"] and iou_xyxy(b["bbox_xyxy"],e["bbox_xyxy"])>=iou_thr:
                if e["confidence"] > b["confidence"]:
                    b.update(e)
                dup = True; break
        if not dup:
            merged.append(e)
    return merged

# ── Traffic light color (brightness-based, position-aware) ───────────────────
def classify_tl_color(crop_bgr: np.ndarray) -> str:
    """
    Divide traffic light crop into 3 equal vertical sections.
    The section with highest average brightness = active light.
    Position → color: top=red, middle=yellow, bottom=green.
    Based on approach from group 15 / group 26.
    """
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 12:
        return "unknown"

    h     = crop_bgr.shape[0]
    third = max(1, h // 3)
    hsv   = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    v     = hsv[:, :, 2]  # brightness channel

    # Keep center 50% of width to ignore background
    w    = crop_bgr.shape[1]
    xpad = w // 4
    v    = v[:, xpad:w-xpad] if w > 4 else v

    top_bright    = float(v[:third].mean())
    mid_bright    = float(v[third:2*third].mean())
    bot_bright    = float(v[2*third:].mean())

    best_val = max(top_bright, mid_bright, bot_bright)
    if best_val < 30:
        return "unknown"

    if top_bright == best_val:   return "red"
    elif mid_bright == best_val: return "yellow"
    else:                        return "green"

# ── YOLO detector ─────────────────────────────────────────────────────────────
class YoloDetector:
    def __init__(self, model_name, conf, person_conf, device):
        self.model       = YOLO(model_name)
        self.conf        = conf
        self.person_conf = person_conf
        self.device      = device

    def infer(self, frame, frame_idx):
        results = self.model.track(
            source=frame, conf=min(self.conf, self.person_conf),
            device=self.device, persist=True, verbose=False,
        )
        dets = []
        for r in results:
            if r.boxes is None: continue
            names = r.names
            for box in r.boxes:
                cls_name = names[int(box.cls.item())]
                if cls_name not in YOLO_KEEP: continue
                conf = float(box.conf.item())
                if cls_name == "person" and conf < self.person_conf: continue
                if cls_name != "person" and conf < self.conf:        continue
                tid = None
                if hasattr(box, "id") and box.id is not None:
                    try: tid = int(box.id.item())
                    except: pass
                dets.append({
                    "frame_idx":   frame_idx,
                    "track_id":    tid,
                    "cls_name":    cls_name,
                    "confidence":  conf,
                    "bbox_xyxy":   [float(v) for v in box.xyxy[0].tolist()],
                    "source_model":"yolo",
                })
        return dets

# ── Grounding DINO detector ───────────────────────────────────────────────────
class GDinoDetector:
    def __init__(self, model_name, device, threshold):
        self.device    = device if torch.cuda.is_available() and device=="cuda" else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model     = AutoModelForZeroShotObjectDetection\
                             .from_pretrained(model_name).to(self.device)
        self.threshold = threshold
        self.labels    = GDINO_PROMPTS

    def infer(self, frame_bgr, frame_idx):
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        inputs  = self.processor(images=img_pil, text=self.labels,
                                 return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs, threshold=self.threshold,
            target_sizes=[(img_pil.height, img_pil.width)],
            text_labels=self.labels,
        )[0]

        dets = []
        for box, score, label in zip(
            results.get("boxes", []),
            results.get("scores", []),
            results.get("text_labels", []),
        ):
            label = str(label).strip().lower()
            if   "traffic light" in label: cls_name = "traffic light"
            elif "stop" in label:          cls_name = "stop sign"
            else:                          continue

            x1,y1,x2,y2 = box.cpu().tolist()
            dets.append({
                "frame_idx":   frame_idx,
                "track_id":    None,
                "cls_name":    cls_name,
                "confidence":  float(score.cpu()),
                "bbox_xyxy":   [x1,y1,x2,y2],
                "source_model":"gdino",
            })
        return dets

# ── Annotation helper ─────────────────────────────────────────────────────────
def annotate(frame, dets):
    vis = frame.copy()
    for d in dets:
        x1,y1,x2,y2 = map(int, d["bbox_xyxy"])
        label = f'{d["cls_name"]} {d["confidence"]:.2f}'
        if d.get("track_id"): label = f'{d["cls_name"]}#{d["track_id"]} {d["confidence"]:.2f}'
        if d.get("tl_color"): label += f' [{d["tl_color"]}]'
        cv2.rectangle(vis,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(vis,label,(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
    return vis

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap  = open_video(args.video)
    info = get_video_info(cap)

    print(f"[DET] Loading YOLO: {args.yolo_model}")
    yolo  = YoloDetector(args.yolo_model, args.yolo_conf, args.person_conf, args.device)

    print(f"[DET] Loading Grounding DINO: {args.gdino_model}")
    gdino = GDinoDetector(args.gdino_model, args.device, args.gdino_threshold)

    writer = cv2.VideoWriter(
        str(out_dir / "detection_overlay.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info["fps"],
        (info["width"], info["height"]),
    )

    all_frames = []
    total = info["frame_count"] if args.max_frames < 0 \
            else min(info["frame_count"], args.max_frames)

    for frame_idx, frame in tqdm(iter_frames(cap), total=total, desc="Detection"):
        if args.max_frames >= 0 and frame_idx >= args.max_frames:
            break

        # YOLO: vehicles + pedestrians
        dets_yolo  = yolo.infer(frame, frame_idx)

        # Grounding DINO: traffic lights + stop signs
        dets_gdino = gdino.infer(frame, frame_idx)

        # Merge: prefer DINO for signs/lights, add YOLO vehicles
        merged = dedupe_cross(dets_yolo, dets_gdino, iou_thr=0.35)
        merged = nms_by_class(merged, iou_thr=0.45)

        # Add traffic light color classification
        h, w = frame.shape[:2]
        for d in merged:
            if d["cls_name"] == "traffic light":
                x1,y1,x2,y2 = [max(0,int(v)) for v in d["bbox_xyxy"]]
                x2 = min(w, x2); y2 = min(h, y2)
                crop = frame[y1:y2, x1:x2]
                d["tl_color"] = classify_tl_color(crop)
            elif d["cls_name"] == "stop sign":
                d["tl_color"] = None

        all_frames.append({"frame_idx": frame_idx, "detections": merged})
        writer.write(annotate(frame, merged))

    writer.release()
    cap.release()

    with open(out_dir / "detections.json", "w") as f:
        json.dump({"video": args.video, "video_info": info,
                   "frames": all_frames}, f, indent=2)

    print(f"Detections → {out_dir / 'detections.json'}")
    print(f"Debug video → {out_dir / 'detection_overlay.mp4'}")


if __name__ == "__main__":
    main()
