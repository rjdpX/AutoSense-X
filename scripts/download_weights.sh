#!/usr/bin/env bash
set -euo pipefail

# Download all model weights into a single folder.
# Usage: ./scripts/download_weights.sh

mkdir -p weights

# CLRerNet (EMA)
if [ ! -f weights/clrernet_culane_dla34_ema.pth ]; then
  wget -P weights \
    https://github.com/hirotomusiker/CLRerNet/releases/download/v0.1.0/clrernet_culane_dla34_ema.pth
fi

# YOLOv11x
if [ ! -f weights/yolo11x.pt ]; then
  wget -P weights \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt
fi

echo "Weights ready in ./weights"
