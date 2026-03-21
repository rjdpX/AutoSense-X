"""Camera calibration and frame undistortion.

Step 1 in the pipeline:
- Use provided Calib/ videos to compute camera intrinsics (K) and distortion (dist).
- Save K and dist to disk.
- Undistort all sequence frames; these are the inputs for every downstream model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def calibrate_from_chessboard(calib_video_dir: Path, board_size=(9, 6), square_size=1.0):
    """Compute K and distortion from chessboard corners.

    Notes:
    - Adjust board_size and square_size to match the provided calibration target.
    - This function expects multiple calibration frames with visible corners.
    """
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []
    imgpoints = []

    video_paths = sorted(calib_video_dir.glob("*.mp4"))
    if not video_paths:
        raise FileNotFoundError(f"No calibration videos found in {calib_video_dir}")

    for video_path in video_paths:
        cap = cv2.VideoCapture(str(video_path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, board_size)
            if found:
                objpoints.append(objp)
                imgpoints.append(corners)
        cap.release()

    if not objpoints:
        raise RuntimeError("No chessboard corners detected. Check board_size/square_size.")

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )
    if not ret:
        raise RuntimeError("Calibration failed.")

    return K, dist


def undistort_video_frames(video_path: Path, output_dir: Path, K: np.ndarray, dist: np.ndarray):
    """Extract and undistort all frames from a single video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_undist = cv2.undistort(frame, K, dist, None, K)
        out_path = output_dir / f"frame_{idx:04d}.png"
        cv2.imwrite(str(out_path), frame_undist)
        idx += 1
    cap.release()


def main():
    parser = argparse.ArgumentParser(description="Calibrate camera and undistort frames.")
    parser.add_argument("--calib_dir", type=Path, required=True)
    parser.add_argument("--seq_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--k_path", type=Path, default=Path("camera_K.npy"))
    parser.add_argument("--dist_path", type=Path, default=Path("dist_coeff.npy"))
    args = parser.parse_args()

    K, dist = calibrate_from_chessboard(args.calib_dir)
    np.save(args.k_path, K)
    np.save(args.dist_path, dist)

    # Undistort frames for every sequence video.
    for video_path in sorted(args.seq_dir.glob("*.mp4")):
        seq_name = video_path.stem
        undist_dir = args.out_dir / seq_name
        undistort_video_frames(video_path, undist_dir, K, dist)


if __name__ == "__main__":
    main()
