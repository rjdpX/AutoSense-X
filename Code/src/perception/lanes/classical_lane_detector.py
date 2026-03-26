from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class LaneLine:
    side:       str              # "left" | "right"
    line_type:  str              # "solid" | "dashed"
    color:      str              # "white" | "yellow"
    points_xy:  list[list[int]]  # [[x1,y1],[x2,y2]] in image pixels

    def to_dict(self) -> Dict:
        return asdict(self)


class ClassicalLaneDetector:
    """
    Classical lane detector following the paper approach:
      - Convert to grayscale → Gaussian blur → Canny edges
      - HoughLinesP on lower half of image only
      - Filter lines with slope < 0.5 (reject horizontal)
      - Take leftmost and rightmost x coordinates (per paper)
      - Temporal smoothing via exponential moving average
    """

    def __init__(self):
        self.prev_left  = None
        self.prev_right = None

    @staticmethod
    def _region_of_interest(mask: np.ndarray) -> np.ndarray:
        """Keep only the lower ~58% of the image where lanes exist."""
        h, w = mask.shape[:2]
        roi  = np.zeros_like(mask)
        polygon = np.array([[
            (int(0.04 * w), h),
            (int(0.38 * w), int(0.58 * h)),
            (int(0.62 * w), int(0.58 * h)),
            (int(0.96 * w), h),
        ]], dtype=np.int32)
        cv2.fillPoly(roi, polygon, 255)
        return cv2.bitwise_and(mask, roi)

    @staticmethod
    def _color_masks(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract white and yellow lane masks via HLS color thresholding."""
        hls    = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white  = cv2.inRange(hls, (0,   0,   170), (179, 255, 255))
        yellow = cv2.inRange(hls, (10,  80,  90),  (35,  255, 255))
        kernel = np.ones((5, 5), np.uint8)
        white  = cv2.morphologyEx(white,  cv2.MORPH_CLOSE, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
        return white, yellow

    @staticmethod
    def _fit_lane(lines, h, prev=None, alpha=0.7):
        """
        Fit a single lane line from detected Hough segments.
        Returns [[x_bottom, y_bottom], [x_top, y_top]] in image pixels.
        Uses temporal smoothing with previous frame.
        """
        if not lines:
            return prev

        xs, ys = [], []
        for x1, y1, x2, y2 in lines:
            xs.extend([x1, x2])
            ys.extend([y1, y2])

        if len(xs) < 2:
            return prev

        try:
            m, b = np.polyfit(xs, ys, 1)
        except Exception:
            return prev

        if abs(m) < 1e-6:
            return prev

        y_bot  = h - 1
        y_top  = int(0.60 * h)
        x_bot  = int((y_bot - b) / m)
        x_top  = int((y_top - b) / m)
        x_bot  = max(0, min(frame_w := xs[0] * 0 + 10000, x_bot))  # will clamp below
        current = [[x_bot, y_bot], [x_top, y_top]]

        if prev is None:
            return current

        smoothed = [
            [int(alpha * current[0][0] + (1 - alpha) * prev[0][0]),
             int(alpha * current[0][1] + (1 - alpha) * prev[0][1])],
            [int(alpha * current[1][0] + (1 - alpha) * prev[1][0]),
             int(alpha * current[1][1] + (1 - alpha) * prev[1][1])],
        ]
        return smoothed

    def detect(self, frame: np.ndarray) -> List[LaneLine]:
        h, w = frame.shape[:2]
        white_mask, yellow_mask = self._color_masks(frame)
        combined = cv2.bitwise_or(white_mask, yellow_mask)
        combined = self._region_of_interest(combined)

        edges     = cv2.Canny(combined, 50, 150)
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=35,
            minLineLength=35,
            maxLineGap=80,
        )

        left_white,  right_white  = [], []
        left_yellow, right_yellow = [], []

        if raw_lines is not None:
            for line in raw_lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1 + 1e-6)

                # Paper: reject horizontal lines (slope < 0.5)
                if abs(slope) < 0.5:
                    continue

                mx = int((x1 + x2) / 2)
                my = int((y1 + y2) / 2)
                my = max(0, min(h - 1, my))
                mx = max(0, min(w - 1, mx))
                is_yellow = yellow_mask[my, mx] > 0

                if slope < 0:  # left lane
                    (left_yellow if is_yellow else left_white).append((x1, y1, x2, y2))
                else:           # right lane
                    (right_yellow if is_yellow else right_white).append((x1, y1, x2, y2))

        lanes: List[LaneLine] = []

        # Use yellow if available, else white (per paper colour priority)
        left_pts  = self._fit_lane_safe(left_yellow  or left_white,  h, w, self.prev_left)
        right_pts = self._fit_lane_safe(right_yellow or right_white, h, w, self.prev_right)

        if left_pts is not None:
            color = "yellow" if len(left_yellow) >= len(left_white) else "white"
            lanes.append(LaneLine(side="left", line_type="solid",
                                  color=color, points_xy=left_pts))
            self.prev_left = left_pts

        if right_pts is not None:
            color = "yellow" if len(right_yellow) >= len(right_white) else "white"
            lanes.append(LaneLine(side="right", line_type="solid",
                                  color=color, points_xy=right_pts))
            self.prev_right = right_pts

        return lanes

    def _fit_lane_safe(self, lines, h, w, prev=None, alpha=0.7):
        if not lines:
            return prev
        xs, ys = [], []
        for x1, y1, x2, y2 in lines:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
        if len(xs) < 2:
            return prev
        try:
            m, b = np.polyfit(xs, ys, 1)
        except Exception:
            return prev
        if abs(m) < 1e-6:
            return prev
        y_bot = h - 1
        y_top = int(0.60 * h)
        x_bot = int((y_bot - b) / m)
        x_top = int((y_top - b) / m)
        x_bot = max(0, min(w - 1, x_bot))
        x_top = max(0, min(w - 1, x_top))
        current = [[x_bot, y_bot], [x_top, y_top]]
        if prev is None:
            return current
        smoothed = [
            [int(alpha * current[0][0] + (1 - alpha) * prev[0][0]),
             int(alpha * current[0][1] + (1 - alpha) * prev[0][1])],
            [int(alpha * current[1][0] + (1 - alpha) * prev[1][0]),
             int(alpha * current[1][1] + (1 - alpha) * prev[1][1])],
        ]
        return smoothed


def draw_lanes(frame: np.ndarray, lanes: List[LaneLine]) -> np.ndarray:
    out     = frame.copy()
    overlay = out.copy()
    for lane in lanes:
        p1    = tuple(lane.points_xy[0])
        p2    = tuple(lane.points_xy[1])
        color = (255, 255, 255) if lane.color == "white" else (0, 215, 255)
        cv2.line(overlay, p1, p2, color, 10)
        cv2.line(out,     p1, p2, color, 3)
        cv2.putText(out, f"{lane.side}_{lane.color}",
                    (p2[0], max(20, p2[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
