#  memory/schemas.py
"""Core dataclasses shared across perception, agent, and memory modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class Tracklet:
    """Represents a tracked object's bounding boxes across frames."""

    track_id: str
    boxes: List[Tuple[int, int, int, int]]  # x1, y1, x2, y2 per frame
    confidence: float = 1.0
    label: Optional[str] = None


@dataclass
class CompressedFrame:
    """Lightweight frame representation after ROI selection/compression."""

    frame_id: str
    timestamp: datetime
    
    # --- 核心 ROI 字段 (对应 TokenCompressor的输出) ---
    rois_bytes: List[bytes] # 包含裁剪后的 ROI 图像（JPEG 字节流）
    rois_metadata: List[str] # 描述每个 ROI (例如: "person conf=0.92")
    
    # --- 可选字段 (设置为 None，避免报错) ---
    montage_path: Optional[Path] = None # 旧字段，设置为可选
    roi_metadata: List[Dict[str, float]] = field(default_factory=list) # 旧字段，设置为可选
    # 如果你的 TokenCompressor 仍然生成 montage_bytes，你也可以把它加回来：
    # montage_bytes: Optional[bytes] = None


@dataclass
class EventClip:
    """Metadata for a short window extracted from the realtime stream."""

    clip_id: str
    start_time: datetime
    end_time: datetime
    tracks: List[Tracklet]
    keyframes: List[Path]
    compressed_tokens: List[CompressedFrame] = field(default_factory=list)
    event_type: str = "generic"
    attributes: Dict[str, float] = field(default_factory=dict)


@dataclass
class WorkingMemoryEntry:
    """Short-term memory entry consumed by the realtime agent."""

    entry_id: str
    event_ref: str
    summary: str
    tool_calls: List[str]
    robot_action: str
    priority: float
    
    # 🌟 关键新增字段：Agent对目标是否找到的最终判断
    # 它可以是 'TARGET_CONFIRMED', 'TARGET_DENIED', 'AKS_TRIGGER' 
    agent_status: str 
    
    sequence_id: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    evidence_paths: List[str] = field(default_factory=list)
    analysis: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict) # 原始 AKS/VLM 状态放在这里

@dataclass
class LongTermMemory:
    """A single fact stored inside the long-term memory service."""

    entity_id: str
    entity_type: str
    attributes: Dict[str, str]
    relations: Dict[str, Sequence[str]]
    vector_embedding: Sequence[float]
    evidence_refs: List[str]
    updated_at: datetime = field(default_factory=datetime.utcnow)
