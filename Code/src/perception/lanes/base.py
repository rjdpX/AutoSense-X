from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from .lane_types import LaneDetectionResult


class BaseLaneDetector(ABC):
    """
    Common interface for all lane detectors.
    """

    @abstractmethod
    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        raise NotImplementedError