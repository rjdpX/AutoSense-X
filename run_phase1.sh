#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 Full Pipeline Runner  (v2)
# Usage: bash run_phase1.sh [scene_name]
#
# If you pass a specific scene name (e.g. "scene1"), only that scene runs.
# Otherwise all scenes are processed.
# ─────────────────────────────────────────────────────────────────────────────

# ── USER CONFIG ───────────────────────────────────────────────────────────────
DATA_DIR="./data/Sequences"       # path to Sequences folder
ASSETS_DIR="./data/Assets"        # path to Assets folder (contains .blend files)
DETECT_OUT="./detections"         # JSONs and debug videos
RENDER_OUT="./Videos"             # final rendered mp4s

BLENDER_BIN="blender"             # full path if not on PATH: /path/to/blender
PYTHON_BIN="python3"

# Detection frame skip — set > 1 to speed things up:
#   1 = process every frame (slow, most accurate)
#   2 = every other frame (2x faster)
#   3 = every 3rd frame  (3x faster, still smooth)
FRAME_SKIP=1

# Blender render samples — lower = faster but noisier
#   16  = fast preview
#   64  = good quality
#   128 = high quality (slow)
SAMPLES=32
# ─────────────────────────────────────────────────────────────────────────────

set -e
mkdir -p "$DETECT_OUT" "$RENDER_OUT"

# Optional: filter to a single scene passed as arg
FILTER_SCENE="${1:-}"

SEQ_NUM=1
for SEQ_DIR in "$DATA_DIR"/scene*/; do
    SEQ_NAME="scene${SEQ_NUM}"

    # Skip if filtering to specific scene
    if [ -n "$FILTER_SCENE" ] && [ "$SEQ_NAME" != "$FILTER_SCENE" ]; then
        SEQ_NUM=$((SEQ_NUM + 1))
        continue
    fi

    echo ""
    echo "═══════════════════════════════════════════════════════"
    echo "  Processing $SEQ_NAME  ($SEQ_DIR)"
    echo "═══════════════════════════════════════════════════════"

    # Find the undistorted front camera video
    VIDEO=$(find "$SEQ_DIR/Undist" -name "*front_undistort*.mp4" 2>/dev/null | head -1)
    if [ -z "$VIDEO" ]; then
        VIDEO=$(find "$SEQ_DIR/Undist" -name "*.mp4" 2>/dev/null | head -1)
    fi
    if [ -z "$VIDEO" ]; then
        VIDEO=$(find "$SEQ_DIR" -name "*.mp4" 2>/dev/null | head -1)
    fi
    if [ -z "$VIDEO" ]; then
        echo "  [WARN] No video found in $SEQ_DIR — skipping"
        SEQ_NUM=$((SEQ_NUM + 1))
        continue
    fi

    VIDEO_STEM=$(basename "${VIDEO%.*}")
    JSON_FILE="$DETECT_OUT/${VIDEO_STEM}_detections.json"
    OUT_VIDEO="$RENDER_OUT/OutputVisualizationVideo_${SEQ_NAME}.mp4"

    echo "  Video  : $VIDEO"
    echo "  JSON   : $JSON_FILE"
    echo "  Output : $OUT_VIDEO"

    # ── Step 1: Detection ─────────────────────────────────────────────────────
    if [ -f "$JSON_FILE" ]; then
        echo "  [1/2] Detection JSON exists — skipping (delete to re-run)"
    else
        echo "  [1/2] Running detection (skip=$FRAME_SKIP)..."
        $PYTHON_BIN phase1_detect.py \
            --input  "$VIDEO" \
            --output "$DETECT_OUT" \
            --skip   "$FRAME_SKIP"
    fi

    # Verify JSON was created
    if [ ! -f "$JSON_FILE" ]; then
        echo "  [ERROR] JSON not found at $JSON_FILE — check detection output"
        SEQ_NUM=$((SEQ_NUM + 1))
        continue
    fi

    # ── Step 2: Blender Render ────────────────────────────────────────────────
    echo "  [2/2] Blender rendering (samples=$SAMPLES)..."
    $BLENDER_BIN --background --python blender_render_phase1.py -- \
        --json    "$JSON_FILE" \
        --assets  "$ASSETS_DIR" \
        --video   "$VIDEO" \
        --output  "$OUT_VIDEO" \
        --samples "$SAMPLES"

    echo "  ✓ Done: $OUT_VIDEO"
    SEQ_NUM=$((SEQ_NUM + 1))
done

echo ""
echo "All done! Rendered videos in: $RENDER_OUT"