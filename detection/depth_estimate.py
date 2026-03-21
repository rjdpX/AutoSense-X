"""Depth estimation with Depth Anything V2 (metric).

Step 4 in the pipeline:
- Run Depth Anything V2 on each undistorted frame.
- Save depth maps for downstream 3D placement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def run_depth_anything(frame_path: Path) -> np.ndarray:
    """Return a metric depth map for a single frame.

    Placeholder: integrate Depth Anything V2 model here.
    """
    # TODO: implement model inference.
    return np.zeros((1, 1), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Run depth estimation on frames.")
    parser.add_argument("--frames_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in sorted(args.frames_dir.glob("*.png")):
        depth = run_depth_anything(frame_path)
        out_path = args.out_dir / f"{frame_path.stem}_depth.npy"
        np.save(out_path, depth)


if __name__ == "__main__":
    main()
