# perception/video_fixed.py
"""video_fixed.py (Optimized: Motion Gate + AKS + Low Latency Queue)"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from memory.schemas_task1 import CompressedFrame, EventClip
from perception.token_compressor_task1 import TokenCompressor
from perception.keyframe_extractor_task1 import KeyframeExtractor
from perception.profiler import StreamProfiler

# ---------------- realtime config ----------------
SAMPLE_FPS = 5              # 目标采样率
SLIDING_WINDOW_SEC = 2.0    # 窗口大小
# [核心修改 1] 队列大小设为 2，实现 "丢帧保实时"
MAX_QUEUE_SIZE = 2          

# [核心修改 2] 预热帧数，跳过前几帧不稳定数据，避免 FPS=0 问题
WARMUP_FRAMES = 10          

AKS_TRIGGER_THRESHOLD = 0.223 
EVENT_COOLDOWN_SEC = 5.0      #这里稍微增大了一点：是因为实时告警需要VLM进行推理。如果同时处理的事件数量太多，会造成巨大延迟。

# [核心修改 3] 运动检测阈值 (像素平均差)
MOTION_THRESHOLD = 7.0      # 可根据实际环境调整，太高会漏检，太低没效果

# 🌟 新增配置 🌟
WINDOW_MAX_DURATION: float = 3 # 事件窗口的最大有效时长限制（秒）
                                # 用于确保 Start/End 帧与 Best 帧的时间距离不会太远。

class MotionGate:
    """Simplified optical-flow-like gate using frame differencing."""
    def __init__(self, motion_threshold: float = 20.0) -> None:
        self.motion_threshold = motion_threshold
        self._last_gray: Optional[np.ndarray] = None
        self._frame_count = 0

    def is_motion(self, frame: np.ndarray) -> bool:
        """返回 True 表示有运动，需要进一步处理；False 表示静止。"""
        # 转灰度并缩小以加速
        small_frame = cv2.resize(frame, (224, 224)) 
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        # 高斯模糊去除噪点
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self._last_gray is None:
            self._last_gray = gray
            return True # 第一帧总是有运动

        diff = cv2.absdiff(self._last_gray, gray)
        self._last_gray = gray
        score = float(np.mean(diff))
        
        # 可选：每 N 帧强制通过一次，防止画面长期静止导致背景更新失败
        self._frame_count += 1
        if self._frame_count % 20 == 0: 
            return True
            
        return score > self.motion_threshold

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

def _jpeg_bytes_from_img(img_bgr: np.ndarray, quality: int = 60) -> bytes:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    buff = io.BytesIO()
    pil.save(buff, format="JPEG", quality=quality)
    return buff.getvalue()

# ---------------- main stream function ----------------
def stream_events_rt(
    source: str, 
    output_dir: str, 
    max_events: int = 5, 
    camera: bool = False, 
    target_text: str | None = None,
    aks_scorer: Optional['AKSScorer'] = None # [修改 1] 接收共享 Scorer
) -> Generator[EventClip, None, None]:
    
    out = Path(output_dir)
    (out / "compressed").mkdir(parents=True, exist_ok=True)
    (out / "debug_vis").mkdir(parents=True, exist_ok=True)

    profiler = StreamProfiler(window_size=20)
    motion_gate = MotionGate(motion_threshold=MOTION_THRESHOLD)

    print(f"[Init] Pipeline Source: {source}")
    compressor = TokenCompressor(out / "compressed")
    
    win_len = int(SAMPLE_FPS * SLIDING_WINDOW_SEC)
    
    # [修改 2 - 性能核心] 避免重复加载模型
    # 如果外部传入了 scorer，我们直接传给 KeyframeExtractor
    if aks_scorer is not None:
        print("[Init] 🟢 Using Shared AKS Scorer instance (Zero-Latency Startup).")
        # 注意：这里我们在初始化时直接传入 scorer，利用了第一部分修改的代码
        kf_extractor = KeyframeExtractor(window_size=win_len, prompt="", scorer=aks_scorer)
    else:
        # 回退逻辑
        init_prompt = target_text if target_text else "initializing..."
        print(f"[Init] ⚠️ Using Internal AKS Scorer (Double Loading Warning).")
        kf_extractor = KeyframeExtractor(window_size=win_len, prompt=init_prompt)

    # Threading
    frame_q: "Queue[tuple[float, np.ndarray]]" = Queue(maxsize=MAX_QUEUE_SIZE)
    stop_flag = {"stop": False}
    
    # --- Producer Thread ---
    def producer():
        print(f"[Realtime] Producer started. Source: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[Realtime] Error: Cannot open source {source}")
            stop_flag["stop"] = True
            return

        last_sample_t = 0.0
        try:
            while not stop_flag["stop"]:
                ret, frame = cap.read()
                if not ret:
                    print("[Realtime] End of stream.")
                    stop_flag["stop"] = True
                    break

                ts = time.time()
                # Sampling
                if ts - last_sample_t >= 1.0 / SAMPLE_FPS:
                    last_sample_t = ts
                    # [核心逻辑] LIFO Queue: 如果满了，移除旧的，放入新的
                    try:
                        frame_q.put((ts, frame), block=False)
                    except Full:
                        try:
                            frame_q.get_nowait() # Drop old frame
                            frame_q.put((ts, frame), block=False)
                        except: pass
                
                if not camera:
                    time.sleep(0.01) # fast forward file
        finally:
            cap.release()
            print("[Realtime] Producer stopped.")

    prod_thread = Thread(target=producer, daemon=True)
    prod_thread.start()

    # --- Consumer Loop ---
    print("[Realtime] Consumer started (AKS Mode).")
    events_emitted = 0
    last_event_time = 0.0
    last_triggered_ts = -1.0  # [新增] 记录上一次触发的关键帧时间戳
    processed_frame_count = 0  # 计数处理过的帧
    
    window_buffer: List[tuple[float, np.ndarray]] = [] 

    try:
        while not stop_flag["stop"] or not frame_q.empty():
            try:
                # 这里的 timeout 很重要，如果 producer 没数据，consumer 应该等待
                ts, frame = frame_q.get(timeout=0.5)
            except Empty:
                continue
            
            # -----------------------------
            # ⭐ 正确计时开始点：成功拿到一帧之后
            # -----------------------------
            proc_start = time.time()
            
            # --- [Step 0] Warmup Logic (预热) ---
            # 跳过前几帧，让 Profiler 和 Motion Gate 稳定
            if processed_frame_count < WARMUP_FRAMES:
                processed_frame_count += 1
                # 依然需要初始化 motion gate 的 last_gray
                motion_gate.is_motion(frame)
                continue

            # --- [Step 1] Motion Gate (运动过滤) ---
            # 如果画面静止，直接跳过 AKS 计算，极大节省算力
            # 注意：这里我们选择直接丢弃静止帧，不放入 window_buffer
            # 这会导致 window 时间跨度变长，但在监控场景这是合理的（"没有动作就不算时间"）
            if not motion_gate.is_motion(frame):
                # print("s", end="", flush=True) # debug: skipped
                continue

            # --- [Step 2] Resize for Processing ---
            # 提前 Resize 到 480p (用于 Buffer 和 Event)
            # 实际上，传给 AKS 的时候内部还会 Resize 到 224
            frame = _prepare_frame_rt(frame, resize_short_side=480)
            
            # --- [Step 3] Add to AKS ---
            # [核心修改 A] 调用 kf_extractor.add_frame 时传入时间戳
            # 此时 kf_extractor 内部使用的是我们注入的 shared aks_scorer
            kf_extractor.add_frame(frame, ts)
            
            # Update Buffer
            window_buffer.append((ts, frame))
            if len(window_buffer) > win_len:
                window_buffer.pop(0)

            # --- [Step 4] Update Profiler ---
            # 只有通过了 Motion Gate 且进入计算流程的帧才统计
            #profiler.update(ts)

            processed_frame_count += 1

            # --- [Step 5] Trigger Logic ---
            # [核心修改 B] 获取关键帧时，同时获取索引
            best_frame, best_score, best_idx = kf_extractor.get_keyframe() 
            if best_frame is None:
                # 如果没有关键帧，则这一帧的处理到此结束
                end_process_ts = time.time() #<--- 计时结束点 2 (非触发帧)
                profiler.update(producer_ts=ts, start_process_ts=proc_start, end_process_ts=end_process_ts)
                processed_frame_count += 1
                continue
            
            # [核心修改 C] 根据索引从 kf_extractor 中获取准确的关键帧时间戳
            # 这样我们就不用依赖 window_buffer 的时间戳了
            best_ts = kf_extractor.timestamps[best_idx]
            
            is_duplicate = (abs(best_ts - last_triggered_ts) < 0.001)
            is_cooldown = (time.time() - last_event_time) < EVENT_COOLDOWN_SEC
            
            if best_score > AKS_TRIGGER_THRESHOLD and not is_cooldown and not is_duplicate:
                
                # [关键] 打印当前的 Prompt 以确认动态更新生效
                current_prompt = aks_scorer.target_text if aks_scorer else target_text
                print(f"\n[EVENT] ➤ Triggered! Score: {best_score:.4f} (Prompt: '{current_prompt}')")
                
                # --- [核心修改 D] 更新 last_triggered_ts 和 last_event_time ---
                last_triggered_ts = best_ts
                last_event_time = time.time()
                
                # --- A. Dynamic Token Compression (Start, Peak, End 时序采样) ---
                compressed_tokens: List[CompressedFrame] = []
                
                frames_list = kf_extractor.frames
                timestamps_list = kf_extractor.timestamps
                window_len = len(frames_list)
                
                # 如果窗口长度小于 3，则回退到简单的邻居采样，以防索引越界
                if window_len < 3:
                    # 至少采样 best_idx
                    selected_indices = {best_idx}
                else:
                    # 1. 确定初始采样索引：Start (0), Peak (best_idx), End (window_len - 1)
                    start_idx = 0
                    end_idx = window_len - 1
                    
                    start_time = timestamps_list[start_idx]
                    end_time = timestamps_list[end_idx]
                    
                    # 2. 时序安全检查：如果窗口时长过长，修剪 Start/End 帧
                    duration = end_time - start_time
                    if duration > WINDOW_MAX_DURATION:
                        
                        # 寻找 Best 帧之前和之后最合适的帧，确保间隔约为 WINDOW_MAX_DURATION / 2
                        
                        # 寻找新的 Start 帧 (向前找到第一个时间戳 <= target_start_time 的索引)
                        target_start_time = timestamps_list[best_idx] - WINDOW_MAX_DURATION / 2
                        new_start_idx = best_idx
                        for i in range(best_idx, -1, -1):
                            if timestamps_list[i] <= target_start_time:
                                new_start_idx = i
                                break
                        start_idx = new_start_idx

                        # 寻找新的 End 帧 (向后找到最后一个时间戳 >= target_end_time 的索引)
                        target_end_time = timestamps_list[best_idx] + WINDOW_MAX_DURATION / 2
                        new_end_idx = best_idx
                        for i in range(best_idx, window_len):
                            if timestamps_list[i] >= target_end_time:
                                break
                            new_end_idx = i
                        end_idx = new_end_idx
                        
                        print(f"[EVENT] Duration trimmed: {duration:.2f}s -> {timestamps_list[end_idx] - timestamps_list[start_idx]:.2f}s")


                    # 3. 确定最终采样集合
                    selected_indices = {start_idx, best_idx, end_idx}
                    
                # 排序确保处理顺序一致
                sorted_indices = sorted(list(selected_indices))
                
                # 4. 遍历并生成 Tokens
                for idx in sorted_indices:
                    nf = frames_list[idx]
                    nts = timestamps_list[idx]
                    
                    # 分数分配：Best帧保持原分，其他帧作为"Context"适当降分/降权 (0.7)
                    if idx == best_idx: 
                        f_score = best_score
                        suffix = "peak"
                    else: 
                        f_score = best_score * 0.7 
                        suffix = "start" if idx == start_idx else "end"
                    
                    # 5. 调用压缩器生成 Token
                    cf = compressor.compress_frame(
                        frame=nf,
                        tracks=[], # 无 YOLO，保持空列表
                        frame_id=f"evt_{events_emitted}_{suffix}",
                        timestamp=datetime.fromtimestamp(nts),
                        frame_score=f_score,
                    )
                    compressed_tokens.append(cf)

                
                end_process_ts = time.time() # <--- 计时结束点 3 (触发帧)
                
                # --- [Step 4] Update Profiler ---
                profiler.update(
                    producer_ts=ts,
                    start_process_ts=proc_start,
                    end_process_ts=end_process_ts # 使用触发帧的准确结束时间
                )
                
                # --- B. Create EventClip ---
                stats = profiler.get_stats() # 获取当前平滑的统计数据
                
                # -------------------------
                #   安全处理 window_buffer
                # -------------------------
                if len(window_buffer) > 0:
                    # ⚠ 注意：window_buffer 的时间是 “motion-filtered time”
                    start_ts = window_buffer[0][0]
                    end_ts = window_buffer[-1][0]
                else:
                    # fallback：第一次触发或 motion gate 跳过太多帧
                    start_ts = best_ts
                    end_ts = best_ts

                # -------------------------
                #       构建事件
                # -------------------------
                event = EventClip(
                    clip_id=f"aks_{int(best_ts * 1000)}",
                    start_time=datetime.fromtimestamp(start_ts),
                    end_time=datetime.fromtimestamp(end_ts),
                    event_type="aks_trigger",
                    keyframes=[],
                    tracks=[],
                    compressed_tokens=compressed_tokens,
                )

                # 添加 profiler 信息
                event.attributes.update({
                    "fps": stats["fps"],
                    "avg_latency_ms": stats["avg_latency_ms"],
                    "max_latency_ms": stats["max_latency_ms"],
                    "rtf": stats["rtf"],
                })

                # [核心修改 4] 移除 profiler.reset()，保持统计连续性
                # profiler.reset() 

                event.attributes["aks_score"] = float(best_score)
                # 使用当前的 Prompt 记录事件
                event.attributes["prompt"] = aks_scorer.target_text if aks_scorer else target_text
                event.montage_bytes = _jpeg_bytes_from_img(best_frame)

                yield event
                
                # --- C. Debug Vis ---
                vis = best_frame.copy()
                # 将性能数据也写在图上
                info_text = f"AKS:{best_score:.2f} | Latency:{stats['avg_latency_ms']:.0f}ms | FPS:{stats['fps']:.1f}"
                cv2.putText(vis, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                vis_path = out / "debug_vis" / f"aks_trigger_{events_emitted}.jpg"
                cv2.imwrite(str(vis_path), vis)

                events_emitted += 1
                last_event_time = time.time()
                
                # [!!! 关键修正: 移除硬限制 !!!]----因为需要等到整个视频读完后再生成报告
                # if events_emitted >= max_events:
                #     stop_flag["stop"] = True
                #     break

    finally:
        print("[Realtime] Consumer stopped.")