#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline.sh  —  Phase 1 Full Pipeline
# Run from tesla_phase1_starter/
#
# Usage:
#   bash Code/scripts/run_pipeline.sh scene1
#   bash Code/scripts/run_pipeline.sh scene10
# ─────────────────────────────────────────────────────────────────────────────

SCENE="${1:-scene1}"
DATA_DIR="data/Sequences/${SCENE}/Undist"
ASSETS_DIR="data/Assets"
OUT_BASE="outputs/${SCENE}"

# Find video
VIDEO=$(find "${DATA_DIR}" -name "*front_undistort*.mp4" 2>/dev/null | head -1)
if [ -z "$VIDEO" ]; then
    echo "[ERROR] No front undistort video found in ${DATA_DIR}"
    exit 1
fi
echo "=========================================="
echo "  Scene:  $SCENE"
echo "  Video:  $VIDEO"
echo "=========================================="

# ── Step 1: Lane detection ─────────────────────────────────────────────────
echo ""
echo "[1/4] Lane detection..."
python Code/scripts/run_lane_detection.py \
    --video   "$VIDEO" \
    --out_dir "${OUT_BASE}_lanes"

# ── Step 2: Object detection ───────────────────────────────────────────────
echo ""
echo "[2/4] Object detection (YOLO + Grounding DINO)..."
python Code/scripts/run_multimodel_detection.py \
    --video       "$VIDEO" \
    --out_dir     "${OUT_BASE}_detection" \
    --yolo_model  yolo11x.pt

# ── Step 3: Build scene JSON ───────────────────────────────────────────────
echo ""
echo "[3/4] Building scene JSON..."
python Code/scripts/build_scene_json.py \
    --video     "$VIDEO" \
    --det_json  "${OUT_BASE}_detection/detections.json" \
    --lane_json "${OUT_BASE}_lanes/lanes.json" \
    --out_dir   "${OUT_BASE}_scene"

# ── Step 4: Blender render ─────────────────────────────────────────────────
echo ""
echo "[4/4] Rendering in Blender..."
blender -b -P Code/scripts/run_blender_render.py -- \
    --scene_dir   "${OUT_BASE}_scene/scene_frames" \
    --out         "outputs/${SCENE}_render.mp4" \
    --fps         30 \
    --frame_step  2 \
    --suv_blend   "${ASSETS_DIR}/Vehicles/SUV.blend" \
    --truck_blend "${ASSETS_DIR}/Vehicles/Truck.blend" \
    --ped_blend   "${ASSETS_DIR}/Pedestrain.blend" \
    --tl_blend    "${ASSETS_DIR}/TrafficSignal.blend" \
    --stop_png    "${ASSETS_DIR}/StopSignImage.png"

echo ""
echo "Done! Output: outputs/${SCENE}_render.mp4"
