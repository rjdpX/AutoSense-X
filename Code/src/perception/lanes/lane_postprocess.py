from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .lane_types import LaneLine, SceneCondition


NUM_SAMPLES_DEFAULT = 22
POINT_ALPHA_DEFAULT = 0.40


def detect_scene_condition(frame: np.ndarray) -> SceneCondition:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())

    is_foggy = brightness > 140 and contrast < 35
    is_dark = brightness < 60

    return SceneCondition(
        is_foggy=is_foggy,
        is_dark=is_dark,
        brightness=brightness,
        contrast=contrast,
    )


def get_roi_polygon(h: int, w: int) -> np.ndarray:
    return np.array([[
        (int(w * 0.05), h),
        (int(w * 0.42), int(h * 0.56)),
        (int(w * 0.58), int(h * 0.56)),
        (int(w * 0.95), h),
    ]], dtype=np.int32)


def apply_roi(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi, get_roi_polygon(h, w), 255)
    return cv2.bitwise_and(mask, roi)


def enhance_frame(frame: np.ndarray, cond: Optional[SceneCondition] = None) -> np.ndarray:
    if cond is None:
        cond = detect_scene_condition(frame)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    if cond.is_foggy:
        clip = 4.0
    elif cond.is_dark:
        clip = 6.0
    else:
        clip = 2.0

    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    if cond.is_dark:
        gamma = 2.2
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        l_eq = cv2.LUT(l_eq, lut)

    out = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def refine_lane_binary(prob_or_mask: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    if prob_or_mask.dtype != np.uint8:
        mask = (prob_or_mask >= threshold).astype(np.uint8) * 255
    else:
        mask = prob_or_mask.copy()
        if mask.max() <= 1:
            mask = mask * 255

    h, w = mask.shape[:2]
    mask = apply_roi(mask)

    sky = int(h * 0.52)
    mask[:sky, :] = 0

    k1 = np.ones((3, 3), np.uint8)
    k2 = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask


def remove_small_components(mask: np.ndarray, min_area: int = 120) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)

    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == label_idx] = 255

    return cleaned


def split_left_right(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape[:2]
    mid = w // 2
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)

    left[:, :mid] = mask[:, :mid]
    right[:, mid:] = mask[:, mid:]

    return left, right


def continuity_score(mask: np.ndarray, points: List[List[int]]) -> float:
    if not points:
        return 0.0

    hits = 0
    total = 0
    h, w = mask.shape[:2]

    for x, y in points:
        x0 = max(0, x - 6)
        x1 = min(w, x + 7)
        y0 = max(0, y - 4)
        y1 = min(h, y + 5)
        patch = mask[y0:y1, x0:x1]
        total += 1
        if np.count_nonzero(patch) > 0:
            hits += 1

    return hits / max(total, 1)


def estimate_classical_lane_direction(frame_bgr: np.ndarray) -> Dict:
    """
    Classical geometry prior:
    estimate dominant left/right lane directions and a shared road heading.
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 60, 160)
    edges = apply_roi(edges)
    edges[:int(h * 0.52), :] = 0

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=max(30, w // 20),
        maxLineGap=max(20, w // 40),
    )

    left_slopes = []
    right_slopes = []
    left_lines = []
    right_lines = []

    if lines is not None:
        for l in lines[:, 0]:
            x1, y1, x2, y2 = map(int, l)
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 4 or abs(dy) < 8:
                continue

            slope = dx / float(dy)  # x as function of y

            # keep only plausible lane-ish lines
            if abs(slope) > 1.2:
                continue

            length = float(np.hypot(dx, dy))
            if length < max(20, w // 30):
                continue

            if slope < -0.02:
                left_slopes.append(slope)
                left_lines.append((x1, y1, x2, y2))
            elif slope > 0.02:
                right_slopes.append(slope)
                right_lines.append((x1, y1, x2, y2))

    def robust_mean(vals: List[float], default: float) -> float:
        if not vals:
            return default
        arr = np.array(vals, dtype=np.float32)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) + 1e-6
        keep = np.abs(arr - med) < 2.5 * mad
        if np.any(keep):
            return float(np.mean(arr[keep]))
        return med

    left_slope = robust_mean(left_slopes, -0.12)
    right_slope = robust_mean(right_slopes, 0.12)

    shared_slope = 0.5 * (left_slope + right_slope)
    if abs(shared_slope) < 0.01:
        shared_slope = -0.02 if (abs(left_slope) > abs(right_slope)) else 0.02

    return {
        "left_slope": left_slope,
        "right_slope": right_slope,
        "shared_slope": shared_slope,
        "num_left_lines": len(left_lines),
        "num_right_lines": len(right_lines),
    }


def sample_polyline_from_mask(
    side_mask: np.ndarray,
    side: str,
    num_samples: int = NUM_SAMPLES_DEFAULT,
) -> Tuple[List[List[int]], float, Dict]:
    """
    Extract boundary points from mask only.
    Final geometric fitting happens later using a shared-direction prior.
    """
    h, w = side_mask.shape[:2]
    y_top = int(h * 0.50)
    ys = np.linspace(h - 1, y_top, num_samples).astype(int)

    raw_points = []
    support_count = 0

    for y in ys:
        y0 = max(0, y - 5)
        y1 = min(h, y + 6)
        band = side_mask[y0:y1, :]

        coords = np.column_stack(np.where(band > 0))
        if len(coords) == 0:
            raw_points.append([-1, int(y)])
            continue

        xs = coords[:, 1]

        if side == "left":
            x = int(xs.max())
        else:
            x = int(xs.min())

        raw_points.append([x, int(y)])
        support_count += 1

    valid = [(x, y) for x, y in raw_points if x >= 0]
    if len(valid) < 5:
        return [], 0.0, {"valid_points": len(valid)}

    continuity = continuity_score(side_mask, [[x, y] for x, y in valid])
    confidence = float(np.clip(0.60 * (support_count / num_samples) + 0.40 * continuity, 0.0, 1.0))

    return [[x, y] for x, y in valid], confidence, {
        "valid_points": len(valid),
        "support_count": support_count,
        "continuity": continuity,
        "fit_type": "raw_boundary_points",
    }


def smooth_points(
    points: List[List[int]],
    prev_points: Optional[List[List[int]]],
    alpha: float = POINT_ALPHA_DEFAULT,
) -> List[List[int]]:
    if prev_points is None or len(prev_points) != len(points):
        return points

    smoothed = []
    for (nx, ny), (px, py) in zip(points, prev_points):
        sx = int(alpha * px + (1.0 - alpha) * nx)
        smoothed.append([sx, ny])

    return smoothed


def resample_points_by_y(
    points: List[List[int]],
    y_values: np.ndarray,
) -> List[List[int]]:
    if not points:
        return []

    pts = np.array(points, dtype=np.float32)
    ys = pts[:, 1]
    xs = pts[:, 0]

    order = np.argsort(ys)
    ys = ys[order]
    xs = xs[order]

    # remove duplicate ys
    uniq_ys, uniq_idx = np.unique(ys, return_index=True)
    uniq_xs = xs[uniq_idx]

    if len(uniq_ys) < 2:
        return []

    out = []
    for y in y_values:
        if y < uniq_ys.min() or y > uniq_ys.max():
            continue
        x = np.interp(y, uniq_ys, uniq_xs)
        out.append([int(x), int(y)])
    return out


def fit_side_with_shared_direction(
    side_points: List[List[int]],
    side: str,
    shared_slope: float,
    h: int,
    w: int,
    y_values: np.ndarray,
    max_adjust: int = 26,
) -> List[List[int]]:
    """
    Fit one side using the shared global road direction, but keep it near
    segmented lane pixels.
    """
    if not side_points:
        return []

    pts = np.array(side_points, dtype=np.float32)
    xs = pts[:, 0]
    ys = pts[:, 1]

    y_ref = float(np.mean(ys))
    x_ref = float(np.mean(xs))

    intercept = x_ref - shared_slope * y_ref

    out = []
    for y in y_values:
        x_base = shared_slope * y + intercept

        near_idx = np.where(np.abs(ys - y) <= 10)[0]
        if len(near_idx) > 0:
            cand_x = xs[near_idx]
            close_x = cand_x[np.abs(cand_x - x_base) <= max_adjust]

            if len(close_x) > 0:
                if side == "left":
                    x_local = float(np.max(close_x))
                else:
                    x_local = float(np.min(close_x))
            else:
                # closest available observed boundary point near this y
                nearest = np.argmin(np.abs(cand_x - x_base))
                x_local = float(cand_x[nearest])
        else:
            x_local = x_base

        #x_final = 0.70 * x_base + 0.30 * x_local
        x_final = 0.60 * x_base + 0.40 * x_local
        x_final = np.clip(x_final, x_base - max_adjust, x_base + max_adjust)
        x_final = np.clip(x_final, 0, w - 1)
        out.append([int(x_final), int(y)])

    return out


def enforce_perspective_lane_width(
    left_pts: List[List[int]],
    right_pts: List[List[int]],
    h: int,
    w: int,
    bottom_width_px: Optional[int] = None,
    top_width_px: Optional[int] = None,
    blend: float = 0.82,
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Enforce a perspective-consistent lane width:
    wider near the bottom, narrower near the top.
    """
    if not left_pts or not right_pts or len(left_pts) != len(right_pts):
        return left_pts, right_pts

    if bottom_width_px is None:
        bottom_width_px = max(520, w // 2)
    if top_width_px is None:
        top_width_px = max(170, w // 7)

    left_arr = np.array(left_pts, dtype=np.float32)
    right_arr = np.array(right_pts, dtype=np.float32)

    y_bottom = float(np.max(left_arr[:, 1]))
    y_top = float(np.min(left_arr[:, 1]))
    denom = max(1.0, y_bottom - y_top)

    new_left = []
    new_right = []

    for (lx, y), (rx, _) in zip(left_pts, right_pts):
        t = (y_bottom - float(y)) / denom  # 0 at bottom, 1 at top
        target_width = (1.0 - t) * bottom_width_px + t * top_width_px

        center_x = 0.5 * (lx + rx)

        lx_target = center_x - target_width / 2.0
        rx_target = center_x + target_width / 2.0

        lx_new = int(blend * lx_target + (1.0 - blend) * lx)
        rx_new = int(blend * rx_target + (1.0 - blend) * rx)

        if rx_new - lx_new < 40:
            cx = (lx_new + rx_new) // 2
            lx_new = cx - 20
            rx_new = cx + 20

        new_left.append([max(0, lx_new), int(y)])
        new_right.append([min(w - 1, rx_new), int(y)])

    return new_left, new_right


def classify_lane_color(frame_bgr: np.ndarray, points_xy: List[List[int]]) -> str:
    if not points_xy:
        return "unknown"

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    white_votes = 0
    yellow_votes = 0
    total = 0

    for x, y in points_xy[::2]:
        x0 = max(0, x - 6)
        x1 = min(frame_bgr.shape[1], x + 7)
        y0 = max(0, y - 6)
        y1 = min(frame_bgr.shape[0], y + 7)
        patch = hsv[y0:y1, x0:x1]
        if patch.size == 0:
            continue

        hch = patch[..., 0]
        s = patch[..., 1]
        v = patch[..., 2]

        white = np.mean((v > 170) & (s < 80))
        yellow = np.mean((hch >= 10) & (hch <= 40) & (s > 60) & (v > 80))

        if white > yellow and white > 0.10:
            white_votes += 1
        elif yellow > white and yellow > 0.08:
            yellow_votes += 1

        total += 1

    if total == 0:
        return "unknown"
    if yellow_votes > white_votes:
        return "yellow"
    if white_votes > 0:
        return "white"
    return "unknown"


def classify_lane_type(mask: np.ndarray, points_xy: List[List[int]]) -> str:
    if not points_xy:
        return "unknown"

    present = []
    h, w = mask.shape[:2]

    for x, y in points_xy:
        x0 = max(0, x - 5)
        x1 = min(w, x + 6)
        y0 = max(0, y - 4)
        y1 = min(h, y + 5)
        patch = mask[y0:y1, x0:x1]
        present.append(1 if np.count_nonzero(patch) > 0 else 0)

    ratio = sum(present) / max(len(present), 1)

    transitions = 0
    for i in range(1, len(present)):
        if present[i] != present[i - 1]:
            transitions += 1

    if ratio > 0.80 and transitions <= 3:
        return "solid"
    if ratio < 0.80 and transitions >= 3:
        return "dashed"
    return "unknown"


def extract_lane_lines_from_probmap(
    frame_bgr: np.ndarray,
    prob_or_mask: np.ndarray,
    source: str = "hybridnets",
    prev_points_by_side: Optional[Dict[str, List[List[int]]]] = None,
    lane_threshold: float = 0.35,
    num_samples: int = NUM_SAMPLES_DEFAULT,
) -> Tuple[List[LaneLine], Dict[str, List[List[int]]], Dict]:
    if prev_points_by_side is None:
        prev_points_by_side = {}

    cond = detect_scene_condition(frame_bgr)
    enhanced = enhance_frame(frame_bgr, cond)

    binary = refine_lane_binary(prob_or_mask, threshold=lane_threshold)
    min_area = 90 if (cond.is_dark or cond.is_foggy) else 120
    binary = remove_small_components(binary, min_area=min_area)

    left_mask, right_mask = split_left_right(binary)
    h, w = binary.shape[:2]

    classical_prior = estimate_classical_lane_direction(enhanced)
    left_guided_slope = 0.75 * classical_prior["left_slope"] + 0.25 * classical_prior["shared_slope"]
    right_guided_slope = 0.75 * classical_prior["right_slope"] + 0.25 * classical_prior["shared_slope"]

    lanes = []
    new_prev = dict(prev_points_by_side)

    left_raw, left_conf, left_info = sample_polyline_from_mask(left_mask, "left", num_samples=num_samples)
    right_raw, right_conf, right_info = sample_polyline_from_mask(right_mask, "right", num_samples=num_samples)

    if not left_raw or not right_raw:
        debug = {
            "condition": cond.to_dict(),
            "num_lanes": 0,
            "binary_nonzero": int(np.count_nonzero(binary)),
            "classical_prior": classical_prior,
        }
        return [], new_prev, debug

    y_min = max(min([p[1] for p in left_raw]), min([p[1] for p in right_raw]))
    y_max = min(max([p[1] for p in left_raw]), max([p[1] for p in right_raw]))
    if y_max - y_min < 30:
        debug = {
            "condition": cond.to_dict(),
            "num_lanes": 0,
            "binary_nonzero": int(np.count_nonzero(binary)),
            "classical_prior": classical_prior,
        }
        return [], new_prev, debug

    y_values = np.linspace(y_max, y_min, num_samples).astype(int)

    left_pts = fit_side_with_shared_direction(
        side_points=left_raw,
        side="left",
        shared_slope=left_guided_slope,
        h=h,
        w=w,
        y_values=y_values,
        max_adjust=max(24, w // 60),
    )
    right_pts = fit_side_with_shared_direction(
        side_points=right_raw,
        side="right",
        shared_slope=right_guided_slope,
        h=h,
        w=w,
        y_values=y_values,
        max_adjust=max(24, w // 60),
    )

    left_pts, right_pts = enforce_perspective_lane_width(
        left_pts,
        right_pts,
        h=h,
        w=w,
        bottom_width_px=int(w * 0.62),
        top_width_px=int(w * 0.24),
        blend=0.78,#1.00
    )

    left_pts = smooth_points(left_pts, prev_points_by_side.get("left"))
    right_pts = smooth_points(right_pts, prev_points_by_side.get("right"))

    extracted = {
        "left": (left_pts, left_conf, left_info, left_mask),
        "right": (right_pts, right_conf, right_info, right_mask),
    }

    for side in ("left", "right"):
        pts, conf, info, side_mask = extracted[side]

        color = classify_lane_color(enhanced, pts)
        line_type = classify_lane_type(side_mask, pts)

        lane = LaneLine(
            side=side,
            line_type=line_type,
            color=color,
            points_xy=pts,
            confidence=conf,
            source=source,
            metadata=info,
        )
        lanes.append(lane)
        new_prev[side] = pts

    debug = {
        "condition": cond.to_dict(),
        "num_lanes": len(lanes),
        "binary_nonzero": int(np.count_nonzero(binary)),
        "classical_prior": classical_prior,
    }

    return lanes, new_prev, debug


def draw_lanes(frame: np.ndarray, lanes: List[LaneLine], show_labels: bool = True) -> np.ndarray:
    out = frame.copy()
    overlay = out.copy()
    cond = detect_scene_condition(frame)

    for lane in lanes:
        pts = np.array(lane.points_xy, dtype=np.int32)
        if len(pts) < 2:
            continue

        if lane.color == "yellow":
            lane_color = (0, 220, 255)
        elif lane.color == "white":
            lane_color = (255, 220, 180)
        else:
            lane_color = (220, 180, 0)

        if lane.confidence > 0.70:
            thickness = 12
        elif lane.confidence > 0.40:
            thickness = 10
        else:
            thickness = 8

        if lane.line_type == "dashed":
            for i in range(0, len(pts) - 1, 2):
                cv2.line(overlay, tuple(pts[i]), tuple(pts[min(i + 1, len(pts) - 1)]), lane_color, thickness)
                cv2.line(out, tuple(pts[i]), tuple(pts[min(i + 1, len(pts) - 1)]), lane_color, 3)
        else:
            for i in range(len(pts) - 1):
                cv2.line(overlay, tuple(pts[i]), tuple(pts[i + 1]), lane_color, thickness)
                cv2.line(out, tuple(pts[i]), tuple(pts[i + 1]), lane_color, 3)

        if show_labels:
            anchor = (pts[-1][0] + 10, max(30, pts[-1][1] - 10))
            label = f"{lane.side} | {lane.color} | {lane.line_type} | {lane.confidence:.2f}"
            cv2.putText(
                out,
                label,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                lane_color,
                2,
                cv2.LINE_AA,
            )

    cond_tags = []
    if cond.is_foggy:
        cond_tags.append("FOG")
    if cond.is_dark:
        cond_tags.append("NIGHT")

    if cond_tags:
        cv2.putText(
            out,
            " | ".join(cond_tags),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 100, 255),
            2,
            cv2.LINE_AA,
        )

    return cv2.addWeighted(overlay, 0.30, out, 0.70, 0.0)