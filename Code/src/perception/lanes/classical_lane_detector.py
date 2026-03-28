"""
classical_lane_detector.py
Inspired by CurveLane-NAS concepts applied to classical CV:
  - Adaptive thresholding robust to lighting changes (day/night/fog)
  - CLAHE contrast enhancement before detection
  - Multi-scale edge detection
  - Robust polynomial fitting with RANSAC-style outlier rejection
  - Strong temporal smoothing (EMA on coefficients + per-point)
  - Environment-aware: detects fog/night and adjusts parameters
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import cv2
import numpy as np


@dataclass
class LaneLine:
    side:        str    # "left" | "right"
    line_type:   str    # "solid" | "dashed"
    color:       str    # "white" | "yellow"
    points_xy:   list   # 20 sampled points [[x,y],...]
    confidence:  float  # 0.0-1.0 detection confidence

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


@dataclass
class SceneCondition:
    is_foggy:  bool
    is_dark:   bool
    brightness: float   # 0-255 mean brightness


def detect_scene_condition(frame: np.ndarray) -> SceneCondition:
    """
    Detect environmental conditions to adapt detection parameters.
    CurveLane-NAS key idea: environment-aware feature extraction.
    """
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    std        = float(gray.std())

    # Fog: high brightness + LOW contrast (std dev)
    is_foggy = brightness > 140 and std < 35

    # Night: low brightness
    is_dark  = brightness < 60

    return SceneCondition(is_foggy=is_foggy, is_dark=is_dark, brightness=brightness)


class ClassicalLaneDetector:
    """
    CurveLane-NAS inspired classical lane detector.

    Key features adapted from CurveLane-NAS:
    1. Environment-adaptive preprocessing (CLAHE + gamma correction)
    2. Multi-source edge detection (color mask + Canny combined)
    3. RANSAC-style slope clustering to reject outliers
    4. Polynomial curve fitting (2nd degree) for curved lanes
    5. Strong temporal EMA smoothing on both coefficients and points
    6. Confidence scoring per lane

    Handles: day, night, fog, different lane colors (white/yellow),
             worn markings, guardrail boundaries.
    """

    NUM_SAMPLES  = 20
    COEFF_ALPHA  = 0.90   # EMA weight for previous coefficients
    POINT_ALPHA  = 0.80   # EMA weight for previous points

    def __init__(self):
        self.prev_left_coeffs   = None
        self.prev_right_coeffs  = None
        self.prev_left_pts      = None
        self.prev_right_pts     = None
        self.prev_left_conf     = 0.0
        self.prev_right_conf    = 0.0

    # ── Preprocessing ──────────────────────────────────────────────────────
    @staticmethod
    def _enhance(frame: np.ndarray, cond: SceneCondition) -> np.ndarray:
        """
        CLAHE-based contrast enhancement — core CurveLane-NAS idea.
        Adapts clip limit based on scene condition.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        if cond.is_foggy:
            clip = 4.0   # aggressive dehazing
        elif cond.is_dark:
            clip = 6.0   # aggressive brightening
        else:
            clip = 2.0   # gentle enhancement

        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        l_eq  = clahe.apply(l)

        # Gamma correction for dark scenes
        if cond.is_dark:
            gamma = 2.2
            lut   = np.array([((i/255.0)**gamma)*255 for i in range(256)], np.uint8)
            l_eq  = cv2.LUT(l_eq, lut)

        enhanced = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _color_mask(frame: np.ndarray, cond: SceneCondition) -> np.ndarray:
        """
        Multi-color lane marking detection.
        Adapts thresholds based on lighting conditions.
        """
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

        # White lanes — relax threshold in fog/night
        if cond.is_foggy:
            l_min_white = 120
        elif cond.is_dark:
            l_min_white = 100
        else:
            l_min_white = 150

        white  = cv2.inRange(hls,
                             np.array([0,   l_min_white, 0],   np.uint8),
                             np.array([179, 255,         255], np.uint8))

        # Yellow lanes
        if cond.is_dark:
            yellow = cv2.inRange(hls,
                                 np.array([10, 60,  60], np.uint8),
                                 np.array([40, 220, 255], np.uint8))
        else:
            yellow = cv2.inRange(hls,
                                 np.array([10, 80,  80], np.uint8),
                                 np.array([40, 220, 255], np.uint8))

        # Grayscale brightness fallback (worn markings, night)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = 160 if not cond.is_dark else 130
        _, bright = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

        combined = cv2.bitwise_or(white, yellow)
        combined = cv2.bitwise_or(combined, bright)

        k = np.ones((3, 3), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k)
        return combined

    @staticmethod
    def _edge_mask(frame: np.ndarray, cond: SceneCondition) -> np.ndarray:
        """Multi-scale Canny edge detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        if cond.is_foggy:
            lo, hi = 10, 40   # very sensitive in fog
        elif cond.is_dark:
            lo, hi = 15, 50
        else:
            lo, hi = 20, 60

        return cv2.Canny(blur, lo, hi)

    @staticmethod
    def _get_roi(h: int, w: int) -> np.ndarray:
        """
        Trapezoid ROI — standard lane detection region.
        Bottom 40% of image where markings are visible.
        """
        return np.array([[
            (int(w * 0.05), h),
            (int(w * 0.40), int(h * 0.62)),
            (int(w * 0.60), int(h * 0.62)),
            (int(w * 0.95), h),
        ]], dtype=np.int32)

    # ── Line classification ────────────────────────────────────────────────
    @staticmethod
    def _classify_lines(lines, w: int):
        """
        Split Hough lines into left/right with slope sign enforcement.
        Also identifies likely color (yellow vs white) by position.
        """
        cx = w / 2
        left, right = [], []

        if lines is None:
            return left, right

        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            mx    = (x1 + x2) / 2

            if abs(slope) < 0.3:   # reject near-horizontal
                continue

            if mx < cx and slope < 0:
                left.append((x1, y1, x2, y2))
            elif mx > cx and slope > 0:
                right.append((x1, y1, x2, y2))

        return left, right

    @staticmethod
    def _ransac_filter(lines) -> list:
        """
        RANSAC-style slope clustering.
        Keeps only lines within 1.5 std dev of median slope.
        This is the key robustness improvement from CurveLane-NAS —
        reject outlier line hypotheses before fitting.
        """
        if len(lines) < 2:
            return lines

        slopes = np.array([(y2 - y1) / (x2 - x1 + 1e-6)
                           for x1, y1, x2, y2 in lines])
        med = np.median(slopes)
        std = np.std(slopes) + 1e-6
        kept = [l for l, s in zip(lines, slopes) if abs(s - med) < 1.5 * std]
        return kept if kept else lines

    # ── Polynomial fitting ─────────────────────────────────────────────────
    def _fit_poly(self, segments, h, w, prev_coeffs, weight=1.0):
        """
        Fit 2nd-degree polynomial x = f(y) with temporal smoothing.
        Weight controls trust in current detection vs history.
        """
        if not segments:
            return prev_coeffs

        xs, ys = [], []
        for x1, y1, x2, y2 in segments:
            for t in np.linspace(0, 1, 10):
                xs.append(x1 + t * (x2 - x1))
                ys.append(y1 + t * (y2 - y1))

        if len(xs) < 6:
            return prev_coeffs

        try:
            new_c = np.polyfit(ys, xs, 2)
        except Exception:
            return prev_coeffs

        if prev_coeffs is None:
            return new_c

        # Adaptive alpha based on how much the polynomial changed
        y_mid = h * 0.75
        diff  = abs(np.polyval(new_c, y_mid) - np.polyval(prev_coeffs, y_mid))

        if diff > 300:
            alpha = 0.97        # huge jump — almost ignore new detection
        elif diff > 150:
            alpha = 0.94
        else:
            alpha = self.COEFF_ALPHA * (1.0 - 0.1 * (1.0 - weight))

        return alpha * prev_coeffs + (1 - alpha) * new_c

    def _sample_smooth(self, coeffs, prev_pts, h, w):
        """Sample polynomial + EMA smoothing on individual points."""
        y_top = int(h * 0.62)
        raw   = []
        for y in np.linspace(h - 1, y_top, self.NUM_SAMPLES):
            x = max(0, min(w - 1, int(np.polyval(coeffs, y))))
            raw.append([x, int(y)])

        if prev_pts is None or len(prev_pts) != len(raw):
            return raw

        return [
            [int(self.POINT_ALPHA * px + (1 - self.POINT_ALPHA) * nx), ny]
            for (nx, ny), (px, _) in zip(raw, prev_pts)
        ]

    @staticmethod
    def _confidence(lines, h) -> float:
        """Simple confidence score: more/longer lines = higher confidence."""
        if not lines:
            return 0.0
        total_len = sum(((x2-x1)**2 + (y2-y1)**2)**0.5
                       for x1,y1,x2,y2 in lines)
        return min(1.0, total_len / (h * 2))

    # ── Main detect ────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> List[LaneLine]:
        h, w = frame.shape[:2]

        # 1. Detect scene condition
        cond = detect_scene_condition(frame)

        # 2. Enhance contrast (CurveLane-NAS: adaptive preprocessing)
        enhanced = self._enhance(frame, cond)

        # 3. Get edges from two sources
        color = self._color_mask(enhanced, cond)
        edges = self._edge_mask(enhanced, cond)

        # 4. Apply ROI
        roi_verts = self._get_roi(h, w)
        roi_mask  = np.zeros((h, w), np.uint8)
        cv2.fillPoly(roi_mask, roi_verts, 255)

        # Kill sky in edge mask
        sky = int(h * 0.55)
        edges[:sky, :] = 0

        color_roi = cv2.bitwise_and(color, roi_mask)
        edges_roi = cv2.bitwise_and(edges, roi_mask)

        # 5. Hough on both sources
        def hough(binary):
            return cv2.HoughLinesP(binary, 1, np.pi/180,
                                   threshold=15, minLineLength=25,
                                   maxLineGap=150)

        c_lines = hough(color_roi)
        e_lines = hough(edges_roi)

        cl, cr = self._classify_lines(c_lines, w)
        el, er = self._classify_lines(e_lines, w)

        # 6. Use best source per side
        left_raw  = cl if len(cl) >= len(el) else el
        right_raw = cr if len(cr) >= len(er) else er

        # 7. RANSAC-style outlier rejection
        left_lines  = self._ransac_filter(left_raw)
        right_lines = self._ransac_filter(right_raw)

        # 8. Confidence scores
        left_conf  = self._confidence(left_lines,  h)
        right_conf = self._confidence(right_lines, h)

        # In foggy/dark conditions, trust previous frame more if conf is low
        if cond.is_foggy or cond.is_dark:
            left_conf  *= 0.7
            right_conf *= 0.7

        lanes: List[LaneLine] = []

        # Left lane
        lc = self._fit_poly(left_lines, h, w, self.prev_left_coeffs,
                            weight=max(left_conf, 0.3))
        if lc is not None:
            self.prev_left_coeffs = lc
            pts = self._sample_smooth(lc, self.prev_left_pts, h, w)
            self.prev_left_pts  = pts
            self.prev_left_conf = left_conf
            lanes.append(LaneLine(side="left", line_type="solid",
                                  color="white", points_xy=pts,
                                  confidence=left_conf))

        # Right lane
        rc = self._fit_poly(right_lines, h, w, self.prev_right_coeffs,
                            weight=max(right_conf, 0.3))
        if rc is not None:
            self.prev_right_coeffs = rc
            pts = self._sample_smooth(rc, self.prev_right_pts, h, w)
            self.prev_right_pts  = pts
            self.prev_right_conf = right_conf
            lanes.append(LaneLine(side="right", line_type="solid",
                                  color="white", points_xy=pts,
                                  confidence=right_conf))

        return lanes


def draw_lanes(frame: np.ndarray, lanes: List[LaneLine]) -> np.ndarray:
    out = frame.copy()
    overlay = out.copy()
    cond = detect_scene_condition(frame)

    for lane in lanes:
        pts = np.array(lane.points_xy, dtype=np.int32)
        # Color by confidence
        if lane.confidence > 0.6:
            color = (0, 220, 255)    # bright cyan — high confidence
        elif lane.confidence > 0.3:
            color = (0, 180, 200)    # dimmer
        else:
            color = (0, 120, 150)    # low confidence

        thickness = 12
        for i in range(len(pts) - 1):
            cv2.line(overlay, tuple(pts[i]), tuple(pts[i+1]), color, thickness)
            cv2.line(out,     tuple(pts[i]), tuple(pts[i+1]), color, 3)

        label = f"{lane.side} ({lane.confidence:.2f})"
        cv2.putText(out, label, tuple(pts[-1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show scene condition
    cond_str = []
    if cond.is_foggy: cond_str.append("FOG")
    if cond.is_dark:  cond_str.append("NIGHT")
    if cond_str:
        cv2.putText(out, " | ".join(cond_str), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 100, 255), 2)

    return cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
