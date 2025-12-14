"""Persist event clips and metadata for offline use."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import cv2

from memory.schemas import EventClip


def save_event_clip(frames: Iterable, clip: EventClip, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_path = output_dir / f"{clip.clip_id}.mp4"
    writer = None
    for frame in frames:
        if writer is None:
            height, width, _ = frame.shape
            writer = cv2.VideoWriter(
                str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height)
            )
        writer.write(frame)
    if writer:
        writer.release()
    meta_path = output_dir / f"{clip.clip_id}.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(clip.__dict__, f, default=str, ensure_ascii=False, indent=2)
    return clip_path
