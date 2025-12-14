# """Utilities to convert raw frames into lightweight compressed tokens."""
# from __future__ import annotations

# from datetime import datetime
# from pathlib import Path
# from typing import Iterable, List

# import cv2
# import numpy as np

# from memory.schemas import CompressedFrame, Tracklet


# class TokenCompressor:
#     """Naive ROI-based token compressor that stitches ROIs into a montage."""

#     def __init__(self, output_dir: Path, tile_size: int = 128) -> None:
#         self.output_dir = output_dir
#         self.tile_size = tile_size
#         output_dir.mkdir(parents=True, exist_ok=True)

#     def compress_frame(
#         self,
#         frame: np.ndarray,
#         tracks: Iterable[Tracklet],
#         frame_id: str,
#         timestamp: datetime,
#     ) -> CompressedFrame:
#         tiles: List[np.ndarray] = []
#         roi_metadata = []
#         resized = cv2.resize(frame, (self.tile_size, self.tile_size))
#         tiles.append(resized)
#         roi_metadata.append(
#             {
#                 "track_id": "scene",
#                 "label": "full",
#                 "confidence": 1.0,
#                 "bbox_norm": [0, 0, 1, 1],
#             }
#         )
#         montage = self._montage(tiles)
#         montage_path = self.output_dir / f"{frame_id}.jpg"
#         cv2.imwrite(str(montage_path), montage)
#         return CompressedFrame(
#             frame_id=frame_id,
#             timestamp=timestamp,
#             montage_path=montage_path,
#             roi_metadata=roi_metadata,
#         )

#     def _montage(self, tiles: List[np.ndarray]) -> np.ndarray:
#         columns = int(np.ceil(np.sqrt(len(tiles))))
#         rows = int(np.ceil(len(tiles) / columns))
#         canvas = np.zeros((rows * self.tile_size, columns * self.tile_size, 3), dtype=np.uint8)
#         for idx, tile in enumerate(tiles):
#             r = idx // columns
#             c = idx % columns
#             canvas[
#                 r * self.tile_size : (r + 1) * self.tile_size,
#                 c * self.tile_size : (c + 1) * self.tile_size,
#             ] = tile
#         return canvas

# perception/token_compressor.py
# 文件: perception/token_compressor.py (适配原 Schema 版本)

from __future__ import annotations
import io
import math  
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import json
import cv2
import numpy as np
from PIL import Image

# 必须导入实际的类定义，以便类型提示正确
from memory.schemas_task0 import CompressedFrame, Tracklet 

# --- [配置常量] ---
PATCH_GRID = 28  
DEFAULT_JPEG_QUALITY = 75

# --- [工具函数] ---

def _smart_resize_for_vlm(image: np.ndarray, scale_factor: float) -> np.ndarray:
    """
    1. 按 scale_factor 缩放原图。
    2. 将长宽对齐到最近的 28 的倍数 (Qwen2.5-VL 约束)。
    """
    h, w = image.shape[:2]
    
    target_h = int(h * scale_factor)
    target_w = int(w * scale_factor)
    
    new_h = int(round(target_h / PATCH_GRID) * PATCH_GRID)
    new_w = int(round(target_w / PATCH_GRID) * PATCH_GRID)
    
    new_h = max(224, new_h)
    new_w = max(224, new_w)
        
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

def _to_jpeg_bytes(image: np.ndarray, quality: int) -> bytes:
    """将 OpenCV 图像转换为 JPEG 字节流。"""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    buff = io.BytesIO()
    pil.save(buff, format="JPEG", quality=quality)
    return buff.getvalue()


# --- [核心类] TokenCompressor ---

class TokenCompressor:
    """
    负责将帧压缩为 VLM 可接受的 Token。
    仅生成一个动态压缩的全帧 Token，并使用 AKS 分数作为伪置信度进行排序。
    """
    def __init__(self, output_dir: Path, target_size: int = 448) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Compressor] Output directory set to {self.output_dir}")

    def compress_frame(
        self,
        frame: np.ndarray,
        tracks: List[Tracklet], # 不用于裁剪，仅用于兼容参数签名
        frame_id: str,
        timestamp: datetime,
        frame_score: Optional[float] = None, # AKS Score
    ) -> CompressedFrame:
        
        rois_bytes: List[bytes] = []
        rois_metadata: List[str] = []
        
        # --- 1. 动态压缩参数计算 (决定全帧的缩放和质量) ---
        if frame_score is None:
            scale = 1.0
            full_frame_quality = DEFAULT_JPEG_QUALITY
            norm_score = 0.5 
        else:
            MIN_SCORE = 0.15
            MAX_SCORE = 0.35
            
            # 归一化分数 [0, 1]
            norm_score = (frame_score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)
            norm_score = max(0.0, min(1.0, norm_score)) 
            
            # 动态调整 Scale 和 Quality
            scale = 0.5 + 0.5 * norm_score
            full_frame_quality = int(50 + 35 * norm_score)
        
        # --- 2. [Token #1: 全帧 Token] (提供上下文) ---
        
        resized_frame = _smart_resize_for_vlm(frame, scale)
        frame_bytes = _to_jpeg_bytes(resized_frame, full_frame_quality)
        
        h, w = resized_frame.shape[:2]
        score_str = f"{frame_score:.3f}" if frame_score is not None else "N/A"
        
        # 3. 设置“伪置信度” (pseudo_conf) 以兼容 RealtimeAgent 的排序逻辑
        pseudo_conf = 0.5 + 0.5 * norm_score
        
        rois_bytes.append(frame_bytes)
        
        # 必须包含 'conf=X.XX'，且 X.XX 是基于帧重要性的分数
        rois_metadata.append(
            f"Full Frame (conf={pseudo_conf:.2f}, AKS={score_str}, Res={w}x{h}, Q={full_frame_quality})"
        )

        # # ----------------------------------------------------
        # # ⚠️ 优化点 1: 移除图像文件写入 (主要 I/O 瓶颈)
        # # ----------------------------------------------------
        # # 🌟 修复：定义 fname 变量，并使用 frame_id 🌟
        # fname = f"{frame_id}.jpg"
        # fpath = self.output_dir / fname
        
        # # 写入图像文件
        # with open(fpath, "wb") as wf:
        #     # 注意: 我们应该写入 frame_bytes，而不是 rois_bytes[0] 或 frame_bytes
        #     # 你的代码中 frame_bytes 变量已包含压缩后的 JPEG 数据
        #     wf.write(frame_bytes) 
            
        # rois_paths: List[Path] = [fpath]
        
        # --- 3. 构建返回对象 ---
        cf = CompressedFrame(
            frame_id=frame_id,
            timestamp=timestamp,
            rois_bytes=rois_bytes, 
            rois_metadata=rois_metadata, 
            
            # 兼容原 Schema 中可选但未使用的字段：
            montage_path=None,             # 保持 None
            roi_metadata=[],               # 保持空列表
        )
        
        # # ----------------------------------------------------
        # # ⚠️ 优化点 2: 移除元数据 JSON 写入 (次要 I/O 瓶颈/Debug用)
        # # ----------------------------------------------------
        # meta = {
        #     "frame_id": frame_id,
        #     "timestamp": str(timestamp),
        #     "aks_score": frame_score,
        #     "compression": {
        #         "scale": scale, # 使用 scale 代替 keep_ratio
        #         "width": w, 
        #         "height": h,
        #         "quality": full_frame_quality
        #     },
        #     "rois": [
        #          {"path": str(rois_paths[i]), "meta": rois_metadata[i]}
        #          for i in range(len(rois_paths))
        #     ],
        # }
        # meta_path = self.output_dir / f"{frame_id}.json"
        # with meta_path.open("w", encoding="utf-8") as f:
        #     json.dump(meta, f, ensure_ascii=False, indent=2)

        return cf