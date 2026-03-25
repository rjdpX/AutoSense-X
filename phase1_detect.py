"""
Phase 1 Detection Pipeline — Multi-model
Models:
  1. YOLOv8x      → vehicles, pedestrians, traffic lights
  2. Grounding DINO → stop signs, road signs (with fallback to YOLO class 11)
  3. OpenCV HSV   → lane detection (classical, reliable)
  4. HSV crop     → traffic light color classification
"""

import cv2
import numpy as np
import json
import os
import argparse
import torch
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
YOLO_MODEL_PATH  = "yolov8x.pt"
CONF_THRESH      = 0.35
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"

COCO_VEHICLE_IDS = {2, 3, 5, 7}   # car, motorcycle, bus, truck
COCO_PERSON_ID   = 0
COCO_TL_ID       = 9
COCO_STOP_ID     = 11

# Try to import Grounding DINO — graceful fallback if not installed
try:
    from groundingdino.util.inference import load_model as gdino_load, predict as gdino_predict
    from groundingdino.util.transforms import T as gdino_T
    from PIL import Image as PILImage
    GDINO_AVAILABLE = True
    print("[INFO] Grounding DINO available")
except ImportError:
    GDINO_AVAILABLE = False
    print("[INFO] Grounding DINO not installed — using YOLO fallback for signs")

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────

_yolo_model  = None
_gdino_model = None

def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO(YOLO_MODEL_PATH)
        _yolo_model.to(DEVICE)
    return _yolo_model

def get_gdino():
    global _gdino_model
    if _gdino_model is None and GDINO_AVAILABLE:
        cfg  = "GroundingDINO_SwinT_OGC.py"
        wts  = "groundingdino_swint_ogc.pth"
        if Path(cfg).exists() and Path(wts).exists():
            _gdino_model = gdino_load(cfg, wts)
            print("[INFO] Grounding DINO model loaded")
        else:
            print(f"[WARN] GDINO weights not found at {cfg} / {wts}")
    return _gdino_model

# ─────────────────────────────────────────────
# TRAFFIC LIGHT COLOR
# ─────────────────────────────────────────────

def classify_tl_color(crop):
    if crop is None or crop.size == 0 or crop.shape[0] < 10:
        return "unknown"
    h, w = crop.shape[:2]
    third = max(h // 3, 1)
    hsv   = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    r1 = cv2.inRange(hsv, np.array([0,  120, 100]), np.array([10, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([160,120, 100]), np.array([180,255, 255]))
    scores = {
        "red":    cv2.bitwise_or(r1, r2)[:third, :].sum(),
        "yellow": cv2.inRange(hsv, np.array([18,100,100]), np.array([35,255,255]))[third:2*third, :].sum(),
        "green":  cv2.inRange(hsv, np.array([40, 60, 60]), np.array([85,255,255]))[2*third:, :].sum(),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 300 else "unknown"

# ─────────────────────────────────────────────
# LANE DETECTION
# ─────────────────────────────────────────────

def detect_lanes(frame):
    h, w  = frame.shape[:2]
    hls   = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

    white_mask  = cv2.inRange(hls, np.array([0,  170,  0]), np.array([255,255,255]))
    yellow_mask = cv2.inRange(hls, np.array([15,  80, 90]), np.array([35, 255,255]))

    roi_top = int(h * 0.42)
    roi_pts = np.array([[
        (int(w*0.02), h),
        (int(w*0.42), roi_top),
        (int(w*0.58), roi_top),
        (int(w*0.98), h)
    ]], dtype=np.int32)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, roi_pts, 255)

    lanes = []
    for color_name, mask in [("white", white_mask), ("yellow", yellow_mask)]:
        masked = cv2.bitwise_and(mask, roi_mask)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        masked = cv2.morphologyEx(masked, cv2.MORPH_CLOSE, k)
        masked = cv2.morphologyEx(masked, cv2.MORPH_OPEN,  k)
        edges  = cv2.Canny(masked, 50, 150)
        lines  = cv2.HoughLinesP(edges, 1, np.pi/180,
                                  threshold=35, minLineLength=50, maxLineGap=100)
        if lines is None:
            continue

        left_lines, right_lines = [], []
        for ln in lines:
            x1,y1,x2,y2 = ln[0]
            if x2 == x1: continue
            slope = (y2-y1)/(x2-x1)
            if abs(slope) < 0.25: continue
            (left_lines if slope < 0 else right_lines).append(ln[0])

        for side_lines, side in [(left_lines,"left"),(right_lines,"right")]:
            if not side_lines: continue
            avg = np.mean(side_lines, axis=0).astype(int)
            x1,y1,x2,y2 = avg
            if x2 == x1: continue
            slope = (y2-y1)/(x2-x1)
            ic    = y1 - slope*x1
            if slope == 0: continue
            y_bot, y_top = h, roi_top
            x_bot = int((y_bot - ic) / slope)
            x_top = int((y_top - ic) / slope)
            x_bot = max(0, min(w, x_bot))
            x_top = max(0, min(w, x_top))

            # Classify solid vs dashed
            num  = 20
            hits = 0
            for i in range(num):
                t  = i / max(num-1,1)
                px = max(0,min(w-1, int(x_top + t*(x_bot-x_top))))
                py = max(0,min(h-1, int(y_top + t*(y_bot-y_top))))
                if masked[py, px] > 50:
                    hits += 1
            style = "dashed" if hits/num < 0.55 else "solid"

            lanes.append({
                "color":  color_name,
                "style":  style,
                "side":   side,
                "points": [[int(x_top), int(y_top)], [int(x_bot), int(y_bot)]]
            })
    return lanes

# ─────────────────────────────────────────────
# YOLO DETECTION
# ─────────────────────────────────────────────

def nms_boxes(detections, iou_thresh=0.45):
    """Remove overlapping bounding boxes keeping highest confidence."""
    if len(detections) <= 1:
        return detections
    # Sort by confidence descending
    dets = sorted(detections, key=lambda x: x["confidence"], reverse=True)
    keep = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [d for d in dets if iou(best["bbox"], d["bbox"]) < iou_thresh]
    return keep

def iou(b1, b2):
    ix1 = max(b1[0],b2[0]); iy1 = max(b1[1],b2[1])
    ix2 = min(b1[2],b2[2]); iy2 = min(b1[3],b2[3])
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    if inter == 0: return 0.0
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter/(a1+a2-inter)

def detect_yolo(frame):
    model   = get_yolo()
    results = model(frame, conf=CONF_THRESH, device=DEVICE, verbose=False)[0]

    vehicles, pedestrians, traffic_lights, stop_signs = [], [], [], []
    h, w = frame.shape[:2]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        bbox = [x1, y1, x2, y2]

        if cls_id == COCO_PERSON_ID:
            pedestrians.append({"bbox": bbox, "confidence": round(conf,3)})

        elif cls_id in COCO_VEHICLE_IDS:
            vehicles.append({"bbox": bbox, "confidence": round(conf,3)})

        elif cls_id == COCO_TL_ID:
            crop  = frame[max(0,y1):y2, max(0,x1):x2]
            color = classify_tl_color(crop)
            traffic_lights.append({"bbox": bbox, "confidence": round(conf,3),
                                    "light_color": color})

        elif cls_id == COCO_STOP_ID:
            stop_signs.append({"bbox": bbox, "confidence": round(conf,3),
                                "label": "stop sign"})

    # Apply NMS to vehicles to remove overlapping detections
    vehicles = nms_boxes(vehicles, iou_thresh=0.45)
    return vehicles, pedestrians, traffic_lights, stop_signs

# ─────────────────────────────────────────────
# GROUNDING DINO DETECTION
# ─────────────────────────────────────────────

GDINO_PROMPT = "stop sign . speed limit sign . yield sign . do not enter sign . road arrow"

def detect_gdino(frame_path):
    """Run Grounding DINO on a saved frame file."""
    model = get_gdino()
    if model is None:
        return []
    try:
        import PIL.Image
        transform = gdino_T.Compose([
            gdino_T.RandomResize([800], max_size=1333),
            gdino_T.ToTensor(),
            gdino_T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        image_pil = PIL.Image.open(frame_path).convert("RGB")
        img_w, img_h = image_pil.size
        image_transformed, _ = transform(image_pil, None)
        boxes, logits, phrases = gdino_predict(
            model=model,
            image=image_transformed,
            caption=GDINO_PROMPT,
            box_threshold=0.3,
            text_threshold=0.25
        )
        results = []
        for box, score, phrase in zip(boxes, logits, phrases):
            # GDINO returns normalized cx,cy,w,h
            cx,cy,bw,bh = box.tolist()
            x1 = int((cx - bw/2) * img_w)
            y1 = int((cy - bh/2) * img_h)
            x2 = int((cx + bw/2) * img_w)
            y2 = int((cy + bh/2) * img_h)
            results.append({
                "bbox": [x1,y1,x2,y2],
                "confidence": round(float(score),3),
                "label": phrase.strip()
            })
        return results
    except Exception as e:
        print(f"[WARN] GDINO inference error: {e}")
        return []

# ─────────────────────────────────────────────
# DEBUG ANNOTATION
# ─────────────────────────────────────────────

def annotate(frame, lanes, vehicles, peds, tls, stop_signs):
    vis = frame.copy()
    lane_bgr = {"white":(255,255,255),"yellow":(0,215,255)}
    for ln in lanes:
        c  = lane_bgr.get(ln["color"],(200,200,200))
        p1 = tuple(ln["points"][0])
        p2 = tuple(ln["points"][1])
        if ln["style"] == "dashed":
            # draw dashed manually
            dist = int(np.hypot(p2[0]-p1[0], p2[1]-p1[1]))
            dx = (p2[0]-p1[0])/(dist or 1)
            dy = (p2[1]-p1[1])/(dist or 1)
            pos, draw = 0, True
            while pos < dist:
                end = min(pos+15, dist)
                if draw:
                    sx,sy = int(p1[0]+dx*pos), int(p1[1]+dy*pos)
                    ex,ey = int(p1[0]+dx*end), int(p1[1]+dy*end)
                    cv2.line(vis,(sx,sy),(ex,ey),c,2)
                pos += 15; draw = not draw
        else:
            cv2.line(vis, p1, p2, c, 3)

    for v in vehicles:
        x1,y1,x2,y2 = v["bbox"]
        cv2.rectangle(vis,(x1,y1),(x2,y2),(255,100,50),2)
        cv2.putText(vis,f"VEH {v['confidence']:.2f}",(x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,100,50),1)
    for p in peds:
        x1,y1,x2,y2 = p["bbox"]
        cv2.rectangle(vis,(x1,y1),(x2,y2),(50,255,50),2)
        cv2.putText(vis,f"PED {p['confidence']:.2f}",(x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(50,255,50),1)
    tl_bgr={"red":(0,0,255),"yellow":(0,215,255),"green":(0,200,0),"unknown":(128,128,128)}
    for tl in tls:
        x1,y1,x2,y2 = tl["bbox"]
        c = tl_bgr.get(tl["light_color"],(128,128,128))
        cv2.rectangle(vis,(x1,y1),(x2,y2),c,2)
        cv2.putText(vis,f"TL:{tl['light_color']}",(x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,c,1)
    for ss in stop_signs:
        x1,y1,x2,y2 = ss["bbox"]
        label = ss.get("label","sign")
        cv2.rectangle(vis,(x1,y1),(x2,y2),(0,0,220),2)
        cv2.putText(vis,label[:15],(x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,220),1)
    return vis

# ─────────────────────────────────────────────
# MAIN PROCESSING
# ─────────────────────────────────────────────

def process_sequence(video_path, output_dir, seq_name, save_debug=True):
    print(f"\n[INFO] Processing: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  {W}x{H} @ {fps:.1f}fps  {total} frames")

    os.makedirs(output_dir, exist_ok=True)

    # Temp frame dir for GDINO (needs file on disk)
    tmp_dir = os.path.join(output_dir, "_tmp_frames")
    os.makedirs(tmp_dir, exist_ok=True)

    writer = None
    if save_debug:
        dbg_path = os.path.join(output_dir, f"{seq_name}_debug.mp4")
        writer   = cv2.VideoWriter(dbg_path,
                       cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))

    all_frames = []
    idx        = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. YOLO detections
        vehs, peds, tls, yolo_stops = detect_yolo(frame)

        # 2. Grounding DINO (every 3rd frame for speed; interpolate in Blender)
        gdino_signs = []
        if GDINO_AVAILABLE and idx % 3 == 0:
            tmp_path = os.path.join(tmp_dir, "frame.jpg")
            cv2.imwrite(tmp_path, frame)
            gdino_signs = detect_gdino(tmp_path)

        # 3. Merge stop signs — prefer GDINO labels, add YOLO fallbacks
        gdino_bboxes = [s["bbox"] for s in gdino_signs]
        all_stops    = list(gdino_signs)
        for ys in yolo_stops:
            # Only add YOLO stop if not already covered by GDINO bbox
            covered = any(
                abs(ys["bbox"][0]-gb[0])<60 and abs(ys["bbox"][1]-gb[1])<60
                for gb in gdino_bboxes
            )
            if not covered:
                all_stops.append(ys)

        # 4. Lane detection
        lanes = detect_lanes(frame)

        frame_data = {
            "frame_index":   idx,
            "timestamp":     round(idx/fps, 4),
            "lanes":         lanes,
            "vehicles":      vehs,
            "pedestrians":   peds,
            "traffic_lights":tls,
            "stop_signs":    all_stops,
        }
        all_frames.append(frame_data)

        if writer:
            vis = annotate(frame, lanes, vehs, peds, tls, all_stops)
            writer.write(vis)

        idx += 1
        if idx % 100 == 0:
            print(f"  Frame {idx}/{total}")

    cap.release()
    if writer:
        writer.release()
        print(f"  Debug → {dbg_path}")

    # Clean up tmp frames
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    json_path = os.path.join(output_dir, f"{seq_name}_detections.json")
    with open(json_path, "w") as f:
        json.dump({
            "sequence": seq_name,
            "fps": fps, "width": W, "height": H,
            "frames": all_frames
        }, f, indent=2)
    print(f"  JSON  → {json_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",    required=True)
    p.add_argument("--output",   default="detections")
    p.add_argument("--no-debug", action="store_true")
    args = p.parse_args()

    inp = Path(args.input)
    if inp.is_file():
        process_sequence(inp, args.output,
                         seq_name=inp.stem,
                         save_debug=not args.no_debug)
    elif inp.is_dir():
        for v in sorted(inp.rglob("*.mp4")):
            process_sequence(v, args.output,
                             seq_name=v.stem,
                             save_debug=not args.no_debug)
    else:
        print(f"[ERROR] {inp} not found")
