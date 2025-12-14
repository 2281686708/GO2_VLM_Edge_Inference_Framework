"""Lightweight detection tool with optional OpenCV dependency."""
from __future__ import annotations

from typing import List

try:  # pragma: no cover - optional dependency guard
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

from memory.schemas_task1 import Tracklet


class DetectionTool:
    name = "detect"

    def __init__(self) -> None:
        pass

    def __call__(self, image_path: str) -> List[Tracklet]:
        if cv2 is None:
            return [Tracklet(track_id="fallback", boxes=[(0, 0, 10, 10)], confidence=1.0)]
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(image_path)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, max_val, _, max_loc = cv2.minMaxLoc(gray)
        h, w = gray.shape
        size = max(int(0.05 * min(h, w)), 10)
        x1 = max(max_loc[0] - size, 0)
        y1 = max(max_loc[1] - size, 0)
        x2 = min(max_loc[0] + size, w)
        y2 = min(max_loc[1] + size, h)
        return [Tracklet(track_id="brightest", boxes=[(x1, y1, x2, y2)], confidence=max_val / 255.0, label="highlight")]
