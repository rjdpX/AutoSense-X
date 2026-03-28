from __future__ import annotations
import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .base import BaseLaneDetector
from .lane_types import LaneDetectionResult
from .lane_postprocess import detect_scene_condition, extract_lane_lines_from_probmap

try:
    import torch
except ImportError as e:
    raise ImportError("PyTorch is required for HybridNetsLaneDetector.") from e


class HybridNetsLaneDetector(BaseLaneDetector):
    """
    Wrapper for the official datvuthanh/HybridNets repo layout.
    """

    def __init__(
        self,
        hybridnets_root: str,
        weights_path: str,
        device: str = "cuda",
        input_size: int = 640,
        lane_threshold: float = 0.35,
        conf_threshold: float = 0.25,
        compound_coef: int = 3,
        project_name: str = "bdd100k",
        backbone_name: str | None = None,
    ):
        self.hybridnets_root = Path(hybridnets_root).resolve()
        self.weights_path = Path(weights_path).resolve()
        self.input_size = int(input_size)
        self.lane_threshold = float(lane_threshold)
        self.conf_threshold = float(conf_threshold)
        self.compound_coef = int(compound_coef)
        self.project_name = project_name
        self.backbone_name = backbone_name

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)

        self.prev_points_by_side: Dict[str, List[List[int]]] = {}

        self.model = self._bootstrap_model()
        self.model.eval()

    def _bootstrap_model(self):
        if not self.hybridnets_root.exists():
            raise FileNotFoundError(f"HybridNets root not found: {self.hybridnets_root}")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"HybridNets weights not found: {self.weights_path}")

        sys.path.insert(0, str(self.hybridnets_root))

        try:
            # Official repo layout
            from backbone import HybridNetsBackbone
            from utils.utils import Params
            from utils.constants import BINARY_MODE, MULTICLASS_MODE
        except Exception as e:
            raise ImportError(
                "Could not import official HybridNets modules from the repo root. "
                "Expected files like backbone.py and utils/ under external/HybridNets."
            ) from e

        project_file = self.hybridnets_root / "projects" / f"{self.project_name}.yml"
        if not project_file.exists():
            raise FileNotFoundError(f"HybridNets project file not found: {project_file}")

        params = Params(str(project_file))

        weight = torch.load(str(self.weights_path), map_location=self.device)

        # Official repo determines seg mode from weight + project config.
        seg_mode = BINARY_MODE if len(params.seg_list) == 1 else MULTICLASS_MODE
        if isinstance(weight, dict) and "seg_mode" in weight:
            seg_mode = weight["seg_mode"]

        model = HybridNetsBackbone(
            compound_coef=self.compound_coef,
            num_classes=len(params.obj_list),
            ratios=eval(params.anchors_ratios),
            scales=eval(params.anchors_scales),
            seg_classes=len(params.seg_list),
            backbone_name=self.backbone_name,
            seg_mode=seg_mode,
        )

        state_dict = weight.get("model", weight) if isinstance(weight, dict) else weight

        cleaned = {}
        for k, v in state_dict.items():
            nk = k[7:] if k.startswith("module.") else k
            cleaned[nk] = v

        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"[HybridNets] Warning: missing keys while loading weights: {len(missing)}")
        if unexpected:
            print(f"[HybridNets] Warning: unexpected keys while loading weights: {len(unexpected)}")

        model = model.to(self.device)
        model.requires_grad_(False)
        return model

    def _preprocess(self, frame_bgr: np.ndarray) -> Tuple[torch.Tensor, Dict]:
        orig_h, orig_w = frame_bgr.shape[:2]

        # Official demos typically use 640x384 for compound_coef=3; keep aspect-resize here.
        in_w = self.input_size
        in_h = 384 if self.input_size == 640 else self.input_size

        resized = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std

        chw = np.transpose(rgb, (2, 0, 1))
        tensor = torch.from_numpy(chw).unsqueeze(0).float().to(self.device)

        meta = {
            "orig_h": orig_h,
            "orig_w": orig_w,
            "in_h": in_h,
            "in_w": in_w,
        }
        return tensor, meta

    def _extract_lane_probmap(self, outputs, meta: Dict) -> np.ndarray:
        """
        Official HybridNets forward commonly returns:
          features, regression, classification, anchors, segmentation
        or a closely related tuple.
        We select the segmentation tensor from the tuple and then use the
        lane channel.
        """
        if not isinstance(outputs, (tuple, list)):
            raise RuntimeError("Unexpected HybridNets forward output format.")

        seg_tensor = None
        for out in outputs:
            if hasattr(out, "shape") and len(out.shape) == 4:
                # segmentation output is typically the 4D map with small channel count
                if out.shape[1] in (2, 3):
                    seg_tensor = out
                    break

        if seg_tensor is None:
            # fallback: choose the last 4D tensor
            four_d = [o for o in outputs if hasattr(o, "shape") and len(o.shape) == 4]
            if not four_d:
                raise RuntimeError("No 4D tensor found in HybridNets outputs.")
            seg_tensor = four_d[-1]

        # HybridNets segmentation output contains drivable + lane heads/channels.
        # We use channel 1 as lane foreground if 2+ channels exist.
        if seg_tensor.shape[1] == 1:
            prob = torch.sigmoid(seg_tensor)[0, 0]
        else:
            sm = torch.softmax(seg_tensor, dim=1)
            lane_ch = 1 if seg_tensor.shape[1] > 1 else 0
            prob = sm[0, lane_ch]

        prob = prob.detach().float().cpu().numpy()
        prob = cv2.resize(prob, (meta["orig_w"], meta["orig_h"]), interpolation=cv2.INTER_LINEAR)
        prob = np.clip(prob, 0.0, 1.0)
        return prob

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        tensor, meta = self._preprocess(frame)

        with torch.no_grad():
            outputs = self.model(tensor)

        lane_prob = self._extract_lane_probmap(outputs, meta)

        lanes, self.prev_points_by_side, debug = extract_lane_lines_from_probmap(
            frame_bgr=frame,
            prob_or_mask=lane_prob,
            source="hybridnets",
            prev_points_by_side=self.prev_points_by_side,
            lane_threshold=self.lane_threshold,
        )

        return LaneDetectionResult(
            lanes=lanes,
            condition=detect_scene_condition(frame),
            debug={
                "backend": "hybridnets",
                "prob_min": float(lane_prob.min()),
                "prob_max": float(lane_prob.max()),
                **debug,
            },
        )