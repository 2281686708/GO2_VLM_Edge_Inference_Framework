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
from video_processor.aks_scorer_task0 import AKSScorer


class KeyframeExtractor:
    """
    AKS-based keyframe selection for realtime sliding windows.
    ...
    """

    def __init__(self, window_size: int = 5, prompt: str = ""):
        self.window_size = window_size
        self.frames = deque(maxlen=window_size)
        self.scores = deque(maxlen=window_size)
        
        # [新增] 存储每帧的时间戳，与 frames/scores 同步
        self.timestamps = deque(maxlen=window_size)

        # AKS scoring module
        self.scorer = AKSScorer(prompt or "something")

    def add_frame(self, frame_bgr, timestamp: float): # <--- [修改点 A] 接受 timestamp
        """
        Add a frame to sliding window and compute its AKS score.
        """
        score, feat = self.scorer.compute(frame_bgr)
        self.frames.append(frame_bgr)
        self.scores.append(score)
        self.timestamps.append(timestamp) # <--- [修改点 B] 存储 timestamp

    def get_keyframe(self):
        """
        Return (best_frame, highest_score, best_index) when window is full.
        Otherwise return (None, None, None).
        """
        if len(self.frames) < self.window_size:
            return None, None, None # <--- [修改点 C] 返回 None, None, None

        scores_np = np.array(self.scores)
        idx = int(scores_np.argmax())
        
        # <--- [修改点 D] 返回索引
        return self.frames[idx], float(scores_np[idx]), idx
