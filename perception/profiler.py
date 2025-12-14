# # perception/profiler.py
# import time
# from collections import deque

# class StreamProfiler:
#     """
#     Rolling window profiler that doesn't reset aggressively.
#     Tracks FPS, Latency, and RTF (Real-Time Factor).
#     """
#     def __init__(self, window_size=20):
#         self.window_size = window_size
        
#         # 存储最近 N 帧的处理耗时 (用于计算处理 FPS 和 RTF 分子)
#         self.process_times = deque(maxlen=window_size)
        
#         # 存储最近 N 帧的端到端延迟
#         self.latencies_ms = deque(maxlen=window_size)
        
#         # [新增] 存储最近 N 帧的视频时间戳 (用于计算 RTF 分母)
#         self.video_timestamps = deque(maxlen=window_size)
        
#         self.last_update_ts = time.time()
#         self.start_time = None 

#     def update(self, frame_ts):
#         """
#         frame_ts: 帧产生的时间戳 (从 producer 传来的 ts)
#         """
#         now = time.time()
#         if self.start_time is None:
#             self.start_time = now

#         # 1. 计算处理间隔 (Wall Clock Delta)
#         # 代表处理上一帧到这一帧经过了多长时间
#         dt = now - self.last_update_ts
#         if dt > 0.001: # 避免极小值导致的除零或噪声
#             self.process_times.append(dt)
#         self.last_update_ts = now

#         # 2. 记录视频时间戳
#         self.video_timestamps.append(frame_ts)

#         # 3. 计算延迟 (当前时间 - 帧产生时间)
#         latency = max((now - frame_ts) * 1000.0, 0.0)
#         self.latencies_ms.append(latency)

#     def get_stats(self):
#         # --- A. FPS (Based on processing speed) ---
#         if len(self.process_times) > 0:
#             avg_dt = sum(self.process_times) / len(self.process_times)
#             fps = 1.0 / avg_dt if avg_dt > 0 else 0.0
#         else:
#             fps = 0.0

#         # --- B. Latency ---
#         if len(self.latencies_ms) > 0:
#             avg_lat = sum(self.latencies_ms) / len(self.latencies_ms)
#             max_lat = max(self.latencies_ms)
#         else:
#             avg_lat = 0.0
#             max_lat = 0.0
            
#         # --- C. RTF (Real Time Factor) ---
#         # RTF = 系统处理实际耗时 / 视频实际经过时间
#         rtf = 0.0
#         if len(self.process_times) > 1 and len(self.video_timestamps) > 1:
#             # 分子：处理这些帧花费的总物理时间
#             total_wall_time = sum(self.process_times)
            
#             # 分母：这些帧覆盖的视频时间长度
#             # 注意：如果 MotionGate 丢帧，video_timestamps 会有跳跃，这正是我们要的“实际经过时间”
#             total_video_time = self.video_timestamps[-1] - self.video_timestamps[0]
            
#             if total_video_time > 0.001:
#                 rtf = total_wall_time / total_video_time
        
#         return {
#             "fps": round(fps, 2),
#             "avg_latency_ms": round(avg_lat, 1),
#             "max_latency_ms": round(max_lat, 1),
#             "rtf": round(rtf, 3)  # 保留3位小数
#         }

#     def reset(self):
#         # 除非显式需要（如切换视频源），否则不再清空
#         pass
import time
from collections import deque


class StreamProfiler:
    """
    精准版实时视频流 profiler：
    - 以 Producer 帧时间戳为基准
    - 正确计算实时延迟
    - 正确计算实时 FPS
    - 正确计算实时因子 RTF
    """
    def __init__(self, window_size=20):
        self.window_size = window_size

        # 存储 Producer 原始时间戳（帧进入系统）
        self.frame_ts = deque(maxlen=window_size)

        # 存储 Consumer 完成处理的时刻（wall clock）
        self.process_ts = deque(maxlen=window_size)

        # 存储 Consumer 真实处理耗时（每帧处理时间 delta_wall）
        self.delta_wall = deque(maxlen=window_size)

    def update(self, producer_ts, start_process_ts, end_process_ts):
        """
        producer_ts        : 帧采集（Producer）时的时间戳
        start_process_ts   : Consumer 开始处理这一帧的时间（wall time）
        end_process_ts     : Consumer 完成处理的时间（wall time）
        """

        self.frame_ts.append(producer_ts)
        self.process_ts.append(end_process_ts)
        self.delta_wall.append(end_process_ts - start_process_ts)

    # ------------------------
    # 统计输出
    # ------------------------
    def get_stats(self):
        if len(self.frame_ts) < 2:
            return {
                "fps": 0,
                "avg_latency_ms": 0,
                "max_latency_ms": 0,
                "rtf": 0
            }

        # ---------- FPS ----------
        avg_wall_interval = sum(self.delta_wall) / len(self.delta_wall)
        fps = 1.0 / avg_wall_interval if avg_wall_interval > 0 else 0

        # ---------- Latency ----------
        latencies = [
            (process_ts - producer_ts) * 1000.0
            for producer_ts, process_ts in zip(self.frame_ts, self.process_ts)
        ]
        avg_latency_ms = sum(latencies) / len(latencies)
        max_latency_ms = max(latencies)

        # ---------- RTF ----------
        total_wall_time = sum(self.delta_wall)
        total_video_time = self.frame_ts[-1] - self.frame_ts[0]
        rtf = total_wall_time / total_video_time if total_video_time > 0 else 0

        return {
            "fps": fps,
            "avg_latency_ms": avg_latency_ms,
            "max_latency_ms": max_latency_ms,
            "rtf": rtf
        }
