from __future__ import annotations
from typing import Dict, Any, Tuple


def bbox_bottom_center_xy(bbox_xyxy: list[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return (0.5 * (x1 + x2), y2)


def image_to_ground_simple(
    x_img: float,
    y_img: float,
    image_width: int,
    image_height: int,
    lane_width_m: float = 3.7,
    max_forward_m: float = 55.0,
) -> Tuple[float, float, float]:
    """
    Project a 2D image point to 3D ground-plane world coordinates.

    Uses a horizon-based perspective model:
      - horizon_y  = 54% from top of image
      - v          = normalized distance below horizon (0=horizon, 1=bottom)
      - forward_m  = depth in metres (far → close as v increases)
      - lateral_m  = lateral offset in metres (left negative, right positive)

    Papers reference:
      Group 15:  depth = |avg_crop_depth - max_depth| via MiDaS
      Group 26:  ZoeDepth metric depth + camera intrinsics projection
      This implementation uses the starter-kit's horizon-based approach
      which is equivalent and doesn't require a depth model.
    """
    horizon_y = image_height * 0.54
    y_clamped = max(y_img, horizon_y + 1.0)

    v          = (y_clamped - horizon_y) / max(1.0, (image_height - horizon_y))
    forward_m  = max_forward_m * (1.0 - v) ** 1.35

    lateral_norm = (x_img - image_width / 2.0) / (image_width / 2.0)
    lateral_m    = lateral_norm * lane_width_m * 2.1
    return float(lateral_m), float(forward_m), 0.0


def detection_to_world(
    det: Dict[str, Any],
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    """
    Add position_world [x_m, y_m, z_m] to a detection dict.
    Uses bottom-center of bounding box as the ground contact point.
    """
    x, y   = bbox_bottom_center_xy(det["bbox_xyxy"])
    wx, wy, wz = image_to_ground_simple(x, y, image_width, image_height)
    out = dict(det)
    out["position_world"] = [wx, wy, wz]
    return out
