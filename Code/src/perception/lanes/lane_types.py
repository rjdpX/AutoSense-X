from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LaneLine:
    side: str                    # "left" | "right" | "adjacent_left" | "adjacent_right"
    line_type: str               # "solid" | "dashed" | "unknown"
    color: str                   # "white" | "yellow" | "unknown"
    points_xy: List[List[int]]   # sampled points [[x, y], ...]
    confidence: float            # 0.0 - 1.0
    source: str = "unknown"      # "classical" | "hybridnets"
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class SceneCondition:
    is_foggy: bool
    is_dark: bool
    brightness: float
    contrast: float

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class LaneDetectionResult:
    lanes: List[LaneLine]
    condition: Optional[SceneCondition] = None
    debug: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "lanes": [l.to_dict() for l in self.lanes],
            "condition": None if self.condition is None else self.condition.to_dict(),
            "debug": self.debug or {},
        }