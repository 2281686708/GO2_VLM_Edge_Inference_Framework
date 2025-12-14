# # keyframe_extractor.py
# import cv2
# import numpy as np


# class KeyframeExtractor:
#     def __init__(self, threshold=8.0):
#         self.threshold = threshold
#         self.prev_gray = None

#     def extract(self, frame):
#         """
#         返回：
#             keyframe (ndarray or None)
#             diff_value (float)
#         """
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#         if self.prev_gray is None:
#             self.prev_gray = gray
#             return frame, 999.0    # 第一帧永远是关键帧

#         diff = cv2.absdiff(self.prev_gray, gray)
#         diff_value = float(np.mean(diff))
#         self.prev_gray = gray

#         # 判定是否为关键帧
#         if diff_value > self.threshold:
#             return frame, diff_value
#         else:
#             return None, diff_value

# perception/keyframe_extractor.py
import numpy as np
from collections import deque
from typing import Optional, TYPE_CHECKING, Tuple

# 仅用于类型提示，防止运行时循环导入
if TYPE_CHECKING:
    from video_processor.aks_scorer_task1 import AKSScorer

class KeyframeExtractor:
    """
    AKS-based keyframe selection for realtime sliding windows.
    Optimized for shared model usage and accurate timestamping.
    """

    def __init__(
        self, 
        window_size: int = 5, 
        prompt: str = "", 
        scorer: Optional['AKSScorer'] = None  # [优化 1] 接收共享 Scorer
    ):
        self.window_size = window_size
        
        # 数据队列：保持三者严格同步 (Frame, Score, Timestamp)
        self.frames = deque(maxlen=window_size)
        self.scores = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size) # [新增] 时间戳队列

        # [优化 1 实现] 优先使用传入的共享实例，避免重复加载模型导致的高延迟
        if scorer is not None:
            self.scorer = scorer
            # 如果传入了 scorer，同步一下 prompt (可选)
            self.prompt = scorer.target_text
        else:
            # 只有没传 scorer 时，才自己初始化 (兼容旧代码，但会慢)
            from video_processor.aks_scorer import AKSScorer
            print(f"[KeyframeExtractor] ⚠️ Initializing INTERNAL AKS Scorer (Slow)...")
            self.scorer = AKSScorer(prompt or "something")
            self.prompt = prompt

    def add_frame(self, frame_bgr, timestamp: float): # [修改 A] 接受 timestamp
        """
        Add a frame to sliding window and compute its AKS score.
        """
        # AKS 计算 (通常耗时 10-30ms)
        score, _ = self.scorer.compute(frame_bgr)
        
        self.frames.append(frame_bgr)
        self.scores.append(score)
        self.timestamps.append(timestamp) # [修改 B] 存储 timestamp

    def get_keyframe(self) -> Tuple[np.ndarray | None, float | None, int | None]:
        """
        Return (best_frame, highest_score, best_index) when window is full.
        """
        if len(self.frames) < self.window_size:
            return None, None, None # [修改 C] 窗口未满

        # 转换为 numpy 寻找最大值索引
        # 注意：这里假设 window_size 不大 (如 10-20)，转换开销可忽略
        scores_np = np.array(self.scores)
        idx = int(scores_np.argmax())
        
        # [修改 D] 返回索引 idx，以便外部通过 kf_extractor.timestamps[idx] 获取精确时间
        return self.frames[idx], float(scores_np[idx]), idx