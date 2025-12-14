"""Histogram-based similarity matcher for user-provided target images."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

from memory.schemas_task0 import EventClip


class TargetMatcher:
    def __init__(self, target_image: Path, threshold: float = 0.6) -> None:
        self.target_image = Path(target_image)
        self.threshold = threshold
        self.target_hist = self._load_histogram(self.target_image)

    def match_event(self, event: EventClip) -> Tuple[bool, Path | None, float]:
        best_score = -1.0
        best_path: Path | None = None
        for compressed in event.compressed_tokens:
            score = self.score_image(compressed.montage_path)
            if score > best_score:
                best_score = score
                best_path = compressed.montage_path
        if best_score >= self.threshold:
            return True, best_path, best_score
        return False, None, best_score

    def score_image(self, image_path: Path) -> float:
        hist = self._load_histogram(image_path)
        return float(np.dot(self.target_hist, hist))

    def _load_histogram(self, image_path: Path) -> np.ndarray:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist


__all__ = ["TargetMatcher"]
