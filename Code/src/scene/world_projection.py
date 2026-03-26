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
    horizon_y = image_height * 0.54
    y_clamped = max(y_img, horizon_y + 1.0)

    v = (y_clamped - horizon_y) / max(1.0, (image_height - horizon_y))
    forward_m = max_forward_m * (1.0 - v) ** 1.35

    lateral_norm = (x_img - image_width / 2.0) / (image_width / 2.0)
    lateral_m = lateral_norm * lane_width_m * 2.1
    return float(lateral_m), float(forward_m), 0.0


def detection_to_world(det: Dict[str, Any], image_width: int, image_height: int) -> Dict[str, Any]:
    x, y = bbox_bottom_center_xy(det["bbox_xyxy"])
    wx, wy, wz = image_to_ground_simple(x, y, image_width, image_height)
    out = dict(det)
    out["position_world"] = [wx, wy, wz]
    return out