"""Realtime video front-end with lightweight motion/YOLO placeholders."""
from __future__ import annotations

import json
import queue
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

import cv2
import numpy as np

from memory.schemas import CompressedFrame, EventClip, Tracklet
from perception.token_compressor import TokenCompressor

# --- 请手动添加这几行 import ---
import time
from queue import Queue, Full, Empty
from threading import Thread
from PIL import Image
import io
# ---------------------------
from memory.schemas import EventClip, CompressedFrame
# >>> [新增/修改]
from ultralytics import YOLO  # 导入 YOLO
from perception.keyframe_extractor import KeyframeExtractor
from pathlib import Path

# -----------------------------
# YOLO 单例
# -----------------------------
_global_yolo = None

def get_yolo():
    global _global_yolo
    if _global_yolo is None:
        print("[Realtime] Loading YOLOv8n model...")
        _global_yolo = YOLO("yolov8s.pt")
    return _global_yolo


class MotionGate:
    """Simplified optical-flow-like gate using frame differencing."""

    def __init__(self, motion_threshold: float = 20.0) -> None:
        self.motion_threshold = motion_threshold
        self._last_gray: Optional[np.ndarray] = None

    def is_motion(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._last_gray is None:
            self._last_gray = gray
            return False
        diff = cv2.absdiff(self._last_gray, gray)
        self._last_gray = gray
        score = float(np.mean(diff))
        return score > self.motion_threshold


class DummyDetector:
    """Placeholder detector returning the brightest spot as a bbox."""

    def detect(self, frame: np.ndarray) -> List[Tracklet]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(gray)
        h, w = gray.shape
        size = max(int(0.05 * min(h, w)), 10)
        x1 = max(max_loc[0] - size, 0)
        y1 = max(max_loc[1] - size, 0)
        x2 = min(max_loc[0] + size, w)
        y2 = min(max_loc[1] + size, h)
        return [Tracklet(track_id="brightest", boxes=[(x1, y1, x2, y2)], confidence=max_val / 255.0, label="highlight")]


class VideoFrontendRT:
    """Drives realtime ingestion, motion gating, and event batching."""

    def __init__(
        self,
        source: str,
        output_dir: Path,
        token_compressor: Optional[TokenCompressor] = None,
        event_length: float = 3.0,
        cooldown: float = 1.0,
        resize_short_side: Optional[int] = 640,
        frame_stride: int = 16,
        max_frames_per_event: Optional[int] = 100,
    ) -> None:
        self.source = source
        self.output_dir = output_dir
        self.token_compressor = token_compressor or TokenCompressor(output_dir / "compressed")
        self.event_length = timedelta(seconds=event_length)
        self.cooldown = timedelta(seconds=cooldown)
        self.motion_gate = MotionGate()
        self.detector = DummyDetector()
        self._event_queue: "queue.Queue[EventClip]" = queue.Queue()
        self.resize_short_side = resize_short_side
        self.frame_stride = max(1, frame_stride)
        self.max_frames_per_event = max_frames_per_event

    def run(self, max_events: Optional[int] = None) -> Iterator[EventClip]:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source}")
        last_event_end = datetime.min
        emitted = 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = 1.0 / fps
        buffer: List[np.ndarray] = []
        timestamps: List[datetime] = []
        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % self.frame_stride != 0:
                    time.sleep(frame_interval / 2)
                    continue
                frame = self._prepare_frame(frame)
                now = datetime.utcnow()
                if self.motion_gate.is_motion(frame) and now - last_event_end > self.cooldown:
                    buffer = [frame.copy()]
                    timestamps = [now]
                    last_event_end = now
                elif buffer:
                    buffer.append(frame.copy())
                    timestamps.append(now)
                    if (
                        now - timestamps[0] >= self.event_length
                        or (
                            self.max_frames_per_event
                            and len(buffer) >= self.max_frames_per_event
                        )
                    ):
                        clip = self._build_event(buffer, timestamps)
                        self._event_queue.put(clip)
                        emitted += 1
                        buffer = []
                        if max_events and emitted >= max_events:
                            break
                time.sleep(frame_interval / 2)
        finally:
            cap.release()
        while not self._event_queue.empty():
            yield self._event_queue.get()

    def _build_event(self, frames: List[np.ndarray], timestamps: List[datetime]) -> EventClip:
        clip_id = f"clip_{int(time.time() * 1000)}"
        keyframe_path = self.output_dir / f"{clip_id}_keyframe.jpg"
        keyframe_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(keyframe_path), frames[len(frames) // 2])
        tracks = []
        compressed_tokens: List[CompressedFrame] = []
        for idx, frame in enumerate(frames):
            detections = self.detector.detect(frame)
            tracks.extend(detections)
            compressed = self.token_compressor.compress_frame(
                frame, detections, f"{clip_id}_f{idx}", timestamps[idx]
            )
            compressed_tokens.append(compressed)
        metadata = EventClip(
            clip_id=clip_id,
            start_time=timestamps[0],
            end_time=timestamps[-1],
            tracks=tracks,
            keyframes=[keyframe_path],
            compressed_tokens=compressed_tokens,
            event_type="motion",
        )
        meta_path = self.output_dir / f"{clip_id}.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(metadata), f, default=str, ensure_ascii=False, indent=2)
        if frames:
            h, w = frames[0].shape[:2]
            print(
                f"[VideoFrontendRT] clip {clip_id}: sampled_frames={len(frames)}, resized_resolution={w}x{h}",
                flush=True,
            )
        return metadata

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.resize_short_side:
            return frame
        h, w = frame.shape[:2]
        short_side = min(h, w)
        if short_side <= self.resize_short_side:
            return frame
        scale = self.resize_short_side / short_side
        new_size = (int(w * scale), int(h * scale))
        return cv2.resize(frame, new_size)


def stream_events(source: str, output_dir: str, max_events: int = 1) -> List[EventClip]:
    frontend = VideoFrontendRT(source=source, output_dir=Path(output_dir))
    return list(frontend.run(max_events=max_events))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run realtime video frontend")
    parser.add_argument("--source", required=True, help="Video file or camera index")
    parser.add_argument("--output", default="artifacts", help="Directory to store events")
    parser.add_argument("--max-events", type=int, default=1)
    args = parser.parse_args()

    events = stream_events(args.source, args.output, args.max_events)
    print(f"Generated {len(events)} events; metadata stored under {args.output}")


# ==========================================
# 新增：实时流处理 (Producer-Consumer 模式)
# ==========================================

# 实时处理参数配置
SAMPLE_FPS = 5              # 每秒采样几帧进行处理
SLIDING_WINDOW_SEC = 3.0    # 滑动窗口保留最近几秒的数据
MAX_QUEUE_SIZE = 32         # 队列最大长度
JPEG_QUALITY = 60           # 图片压缩质量
MONTAGE_COLS = 3            # 拼图列数

def _jpeg_bytes_from_img(img_bgr, quality=JPEG_QUALITY):
    """将 OpenCV 图像转换为 JPEG 字节流"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    buff = io.BytesIO()
    pil.save(buff, format="JPEG", quality=quality)
    return buff.getvalue()

def _prepare_frame_rt(frame: np.ndarray, resize_short_side: Optional[int] = 640) -> np.ndarray:
    if not resize_short_side:
        return frame
    h, w = frame.shape[:2]
    short_side = min(h, w)
    if short_side <= resize_short_side:
        return frame
    scale = resize_short_side / short_side
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(frame, new_size)

def stream_events_rt(source, output_dir, max_events=5, camera=False, target_text: str = None):
    """
    实时流处理入口：生产者-消费者模型
    增加了语义触发过滤逻辑：只有检测到与 target_text 相关的物体时才生成事件。
    """
    output_dir = Path(output_dir)
    (output_dir / "compressed").mkdir(parents=True, exist_ok=True)

    # 初始化模型
    print("[Realtime] Loading YOLOv8n model...")
    detector = get_yolo()
    print("[Realtime] Model loaded.")
    
    token_compressor = TokenCompressor(output_dir / "compressed")
    keyframe_threshold = 8.0
    kf_extractor = KeyframeExtractor(threshold=keyframe_threshold)

    # 线程安全的队列
    frame_q = Queue(maxsize=MAX_QUEUE_SIZE)
    stop_flag = {"stop": False}

    # --- 生产者：只负责读图 ---
    def producer():
        print(f"[Realtime] Producer started. Source: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[Realtime] Error: Cannot open source {source}")
            stop_flag["stop"] = True
            return

        last_sample_t = 0.0
        while not stop_flag["stop"]:
            ret, frame = cap.read()
            if not ret:
                print("[Realtime] End of stream.")
                stop_flag["stop"] = True
                break
            
            ts = time.time()
            if ts - last_sample_t >= 1.0 / SAMPLE_FPS:
                last_sample_t = ts
                try:
                    frame_q.put((ts, frame), block=False)
                except Full:
                    try:
                        frame_q.get_nowait()
                        frame_q.put((ts, frame), block=False)
                    except (Empty, Full):
                        pass
            
            if not camera:
                time.sleep(0.03) 

        cap.release()
        print("[Realtime] Producer stopped.")

    # --- 消费者：负责处理逻辑 ---
    prod_t = Thread(target=producer, daemon=True)
    prod_t.start()

    print("[Realtime] Consumer started (Main Thread).")
    events_emitted = 0
    window = []
    
    while not stop_flag["stop"] or not frame_q.empty():
        try:
            ts, frame = frame_q.get(timeout=0.5)
        except Empty:
            continue
            
        # [重要] 对帧进行缩放，确保 YOLO 输入尺寸合适 (640)
        frame = _prepare_frame_rt(frame, resize_short_side=640)
        
        # 打印点，表示正在活着
        print(".", end="", flush=True)
        
        window.append((ts, frame))
        now = time.time()
        if window and (now - window[0][0]) > SLIDING_WINDOW_SEC:
            window.pop(0)

        # --- 核心逻辑：积攒够帧数后进行检测与过滤 ---
        if len(window) >= 5:
            frame_id = events_emitted

            # 1. 关键帧处理
            key_frame, diff_value = kf_extractor.extract(window[len(window)//2][1])
            
            # 2. YOLO 推理
            detector = get_yolo()
            # 注意：此处使用关键帧进行检测
            results = detector(key_frame, verbose=False) 
            r = results[0]

            # 3. 提取 Tracklet
            detected_tracks = []
            for box in r.boxes:
                coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = r.names[cls_id]

                # [优化] 降低阈值以提高召回率，通过下面的逻辑进行过滤
                if conf > 0.15: 
                    detected_tracks.append(
                        Tracklet(
                            track_id=f"{label}_{len(detected_tracks)}",
                            boxes=[tuple(coords)],
                            label=label,
                            confidence=conf
                        )
                    )

            # ============================================================
            # ★★★ [新增] 语义触发过滤器 (Semantic Trigger Filter) ★★★
            # ============================================================
            is_relevant = False
            trigger_reason = ""
            current_labels = set(t.label.lower() for t in detected_tracks if t.label)

            if not target_text or target_text.lower() == "something":
                # 如果没有特定目标，只要检测到任何物体就触发（过滤掉纯空镜头）
                if len(detected_tracks) > 0:
                    is_relevant = True
                    trigger_reason = f"General detection: {current_labels}"
            else:
                # 如果有特定目标，检查 YOLO 标签是否出现在 target_text 中
                # 这是一个简单的关键词匹配，例如 target="find a dog", label="dog" -> Hit
                for label in current_labels:
                    if label in target_text.lower():
                        is_relevant = True
                        trigger_reason = f"Matched keyword: '{label}'"
                        break
            
            if not is_relevant:
                # [未命中]：清空窗口，跳过本次循环，不生成事件
                # 只有当检测到了东西但不匹配时才打印日志，避免空镜头刷屏
                if len(detected_tracks) > 0:
                    print(f"\n[Filter] Ignored objects {current_labels} (Target: '{target_text}')")
                
                window = [] # 清空窗口，重新积攒新的 5 帧
                continue    # !!! 重要：直接进入下一次循环 !!!

            # [命中]：打印触发原因，继续执行后续流程
            print(f"\n[Realtime] ➤ TRIGGERED Event #{events_emitted+1}: {trigger_reason}")

            # ============================================================
            # 4. 只有触发后，才进行 Token 压缩和事件生成
            # ============================================================
            
            # 保存调试用的关键帧和 YOLO 图 (可选)
            if events_emitted < 5:
                debug_dir = Path(output_dir) / "debug_vis"
                debug_dir.mkdir(parents=True, exist_ok=True)
                annotated_bgr = cv2.cvtColor(r.plot(), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(debug_dir / f"yolo_trigger_{events_emitted}.jpg"), annotated_bgr)

            # Token 压缩
            compressed_tokens = []
            for i, (ts_f, f) in enumerate(window):
                cf = token_compressor.compress_frame(
                    f,
                    detected_tracks, # 使用触发时的检测结果进行抠图
                    frame_id=f"rt_{int(ts_f*1000)}_{i}",
                    timestamp=datetime.fromtimestamp(ts_f)
                )
                compressed_tokens.append(cf)

            # 构造事件
            event = EventClip(
                clip_id=f"rt_{int(window[0][0]*1000)}",
                start_time=datetime.fromtimestamp(window[0][0]),
                end_time=datetime.fromtimestamp(window[-1][0]),
                event_type="detection",
                keyframes=[],
                tracks=detected_tracks,
                compressed_tokens=compressed_tokens,
            )
            
            # 兼容旧逻辑的字节流
            event.montage_bytes = _jpeg_bytes_from_img(key_frame)

            yield event
            events_emitted += 1
            window = []

            if events_emitted >= max_events:
                stop_flag["stop"] = True
                break
                
    prod_t.join(timeout=1.0)

