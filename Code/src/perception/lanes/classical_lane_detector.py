from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class LaneLine:
    side: str
    line_type: str
    color: str
    points_xy: list[list[int]]

    def to_dict(self) -> Dict:
        return asdict(self)


class ClassicalLaneDetector:
    def __init__(self):
        self.prev_left = None
        self.prev_right = None

    @staticmethod
    def _region_of_interest(mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape[:2]
        roi = np.zeros_like(mask)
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
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        white = cv2.inRange(hsv, (0, 0, 170), (179, 70, 255))
        yellow = cv2.inRange(hsv, (10, 50, 80), (45, 255, 255))

        kernel = np.ones((5, 5), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
        return white, yellow

    @staticmethod
    def _fit_from_lines(lines, h, prev=None):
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

        y_bottom = h - 1
        y_top = int(0.60 * h)
        x_bottom = int((y_bottom - b) / m)
        x_top = int((y_top - b) / m)
        current = [[x_bottom, y_bottom], [x_top, y_top]]

        if prev is None:
            return current

        alpha = 0.7
        smoothed = [
            [
                int(alpha * current[0][0] + (1 - alpha) * prev[0][0]),
                int(alpha * current[0][1] + (1 - alpha) * prev[0][1]),
            ],
            [
                int(alpha * current[1][0] + (1 - alpha) * prev[1][0]),
                int(alpha * current[1][1] + (1 - alpha) * prev[1][1]),
            ],
        ]
        return smoothed

    def detect(self, frame: np.ndarray) -> List[LaneLine]:
        h, w = frame.shape[:2]
        white_mask, yellow_mask = self._color_masks(frame)
        combined = cv2.bitwise_or(white_mask, yellow_mask)
        combined = self._region_of_interest(combined)

        edges = cv2.Canny(combined, 50, 150)
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=35,
            minLineLength=35,
            maxLineGap=80,
        )

        left_white, right_white, left_yellow, right_yellow = [], [], [], []

        if raw_lines is not None:
            for line in raw_lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1 + 1e-6)
                if abs(slope) < 0.25:
                    continue

                mx = int((x1 + x2) / 2)
                my = int((y1 + y2) / 2)
                is_yellow = yellow_mask[min(max(my, 0), h - 1), min(max(mx, 0), w - 1)] > 0

                if slope < 0:
                    (left_yellow if is_yellow else left_white).append((x1, y1, x2, y2))
                else:
                    (right_yellow if is_yellow else right_white).append((x1, y1, x2, y2))

        lanes: List[LaneLine] = []

        left_pts = self._fit_from_lines(left_yellow or left_white, h, prev=self.prev_left)
        right_pts = self._fit_from_lines(right_yellow or right_white, h, prev=self.prev_right)

        if left_pts is not None:
            left_color = "yellow" if len(left_yellow) >= len(left_white) else "white"
            lanes.append(LaneLine(side="left", line_type="solid", color=left_color, points_xy=left_pts))
            self.prev_left = left_pts

        if right_pts is not None:
            right_color = "yellow" if len(right_yellow) >= len(right_white) else "white"
            lanes.append(LaneLine(side="right", line_type="solid", color=right_color, points_xy=right_pts))
            self.prev_right = right_pts

        return lanes


def draw_lanes(frame: np.ndarray, lanes: List[LaneLine]) -> np.ndarray:
    out = frame.copy()
    overlay = out.copy()

    for lane in lanes:
        p1 = tuple(lane.points_xy[0])
        p2 = tuple(lane.points_xy[1])
        color = (255, 255, 255) if lane.color == "white" else (0, 255, 255)
        cv2.line(overlay, p1, p2, color, 10)
        cv2.line(out, p1, p2, color, 4)
        cv2.putText(
            out,
            f"{lane.side}_{lane.color}",
            (p2[0], max(20, p2[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
    return out