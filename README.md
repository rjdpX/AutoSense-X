# Einstein Viz — Phase 1: Tesla FSD Visualization

Bird's-eye 3D visualization of self-driving car sensor data, inspired by Tesla's FSD dashboard. Detects vehicles, pedestrians, traffic lights, stop signs, and lane markings from dashcam footage and renders them in a clean 3D scene using Blender.

---

## System Requirements

- **OS**: Ubuntu 22.04+ (tested on Ubuntu 24)
- **GPU**: NVIDIA GPU with CUDA support (RTX series recommended)
  - At least 6GB VRAM for smooth rendering
- **RAM**: 16GB+
- **Disk**: ~5GB free for frames output
- **Python**: 3.10 (via Miniconda)
- **Blender**: 5.1+ (installed via snap)

---

## Installation

### 1. Install Miniconda (if not already installed)
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```

### 2. Create and activate the conda environment
```bash
conda create -n tesla_viz python=3.10 -y
conda activate tesla_viz
```

### 3. Install PyTorch with CUDA
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```
> If you don't have an NVIDIA GPU, use the CPU version instead:
> `conda install pytorch torchvision torchaudio cpuonly -c pytorch -y`

### 4. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 5. Install Blender via snap
```bash
sudo snap install blender --classic
blender --version   # should show 5.1+
```

### 6. Install ffmpeg
```bash
sudo apt install ffmpeg -y
```

### 7. Verify everything works
```bash
python -c "
import torch, cv2
from ultralytics import YOLO
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('OpenCV:', cv2.__version__)
model = YOLO('yolov8x.pt')  # auto-downloads ~130MB on first run
print('YOLOv8: OK')
"
```

---

## Project Structure

```
Einstein_viz/
├── data/
│   ├── Assets/                          # 3D Blender models
│   │   ├── Vehicles/
│   │   │   ├── SUV.blend                # Main vehicle asset used
│   │   │   ├── SedanAndHatchback.blend
│   │   │   ├── Truck.blend
│   │   │   └── ...
│   │   ├── Pedestrain.blend
│   │   ├── StopSign.blend
│   │   ├── StopSignImage.png            # Stop sign texture
│   │   ├── TrafficSignal.blend
│   │   └── ...
│   └── Sequences/
│       ├── scene1/
│       │   ├── Undist/                  # Undistorted videos (use these)
│       │   │   ├── *front_undistort.mp4
│       │   │   └── ...
│       │   └── contents.md
│       ├── scene2/
│       └── ... (scene1 through scene13)
├── detections/                          # Auto-created: detection JSONs + debug videos
├── Videos/                              # Auto-created: final rendered MP4s
├── phase1_detect.py                     # Step 1: Run YOLO detections
├── blender_render_phase1.py             # Step 2: Blender 3D render
├── run_phase1.sh                        # Run full pipeline for all scenes
├── requirements.txt
└── README.md
```

---

## Running the Pipeline

### Option A — Single scene (recommended for testing first)

**Step 1: Run detections**
```bash
conda activate tesla_viz
cd ~/Downloads/Einstein_viz

python phase1_detect.py \
  --input data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
  --output detections/
```
This creates:
- `detections/*_detections.json` — detection data per frame
- `detections/*_debug.mp4` — preview with bounding boxes overlaid

**Step 2: Check debug video** (verify detections look good before rendering)
```bash
vlc detections/*_debug.mp4
# or
mpv detections/*_debug.mp4
```

**Step 3: Render with Blender**
```bash
blender --background --python blender_render_phase1.py -- \
  --json   detections/2023-02-14_11-04-07-front_undistort_detections.json \
  --assets data/Assets \
  --video  data/Sequences/scene1/Undist/2023-02-14_11-04-07-front_undistort.mp4 \
  --output Videos/OutputVisualizationVideo_scene1.mp4 \
  --samples 8
```

Output: `Videos/OutputVisualizationVideo_scene1.mp4`

---

### Option B — All 13 scenes at once

```bash
bash run_phase1.sh
```

> Edit the top of `run_phase1.sh` to set `FRAME_SKIP` and `SAMPLES` if needed.

---

## Speed Tips

| Setting | Value | Effect |
|---|---|---|
| `--samples 8` | 8 | Fast, good quality (recommended) |
| `--samples 16` | 16 | Better quality, ~2x slower |
| `--samples 32` | 32 | High quality, ~4x slower |
| `FRAME_SKIP=2` in run_phase1.sh | Process every 2nd frame | 2x faster detection |

GPU rendering is **automatically enabled** if an NVIDIA GPU is detected. You should see:
```
[GPU] ✓ OPTIX: NVIDIA GeForce RTX ...
```
in the Blender output. Monitor GPU usage with `watch -n 1 nvidia-smi`.

---

## What Each Script Does

### `phase1_detect.py`
Runs YOLOv8x on each video frame to detect:
- **Vehicles** (cars, buses, trucks, motorcycles)
- **Pedestrians**
- **Traffic lights** + color (red/yellow/green via HSV)
- **Stop signs**
- **Lane lines** (white/yellow, solid/dashed via OpenCV HLS)

Saves per-frame JSON to `detections/`.

### `blender_render_phase1.py`
Reads the JSON and builds a 3D Blender scene:
- Bird's-eye Tesla FSD camera angle
- Gray road with red curbs, yellow center lines, white dashed lanes
- Black ego car (SUV asset) centered at bottom
- Gray SUV models for detected vehicles (lane-snapped, no overlap)
- Dark human silhouettes for pedestrians
- Traffic light with colored glow discs
- Red octagon stop sign with STOP text
- Renders RGBA PNG frames then composites over original video using OpenCV

---

## Troubleshooting

**`blender: command not found`**
```bash
sudo snap install blender --classic
```

**`YOLO download stuck`** — first run downloads `yolov8x.pt` (~130MB), just wait.

**Dark/black output frames** — make sure `--samples` is at least 8 and GPU is enabled.

**Stop sign not showing** — only appears when YOLO detects one in that scene. Check `contents.md` in the sequence folder to see what's in each scene.

**Cars overlapping** — this is controlled by the lane-slot system in `blender_render_phase1.py`. Max 8 cars shown per frame, minimum 9m depth separation and snapped to 6 fixed lane positions.
