from __future__ import annotations
import cv2
from pathlib import Path
from typing import Generator, Tuple


def open_video(video_path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    return cap


def get_video_info(cap: cv2.VideoCapture) -> dict:
    return {
        "fps":         float(cap.get(cv2.CAP_PROP_FPS) or 30.0),
        "width":       int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height":      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def iter_frames(cap: cv2.VideoCapture) -> Generator[Tuple[int, any], None, None]:
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
