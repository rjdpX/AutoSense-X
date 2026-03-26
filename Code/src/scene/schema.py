from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List


@dataclass
class SceneFrame:
    frame_idx:    int
    timestamp_sec: float
    image_width:  int
    image_height: int
    objects:      List[Dict[str, Any]]
    lanes:        List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
