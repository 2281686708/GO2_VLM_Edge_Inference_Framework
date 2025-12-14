#video_processor/aks_scorer.py
import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel

# 本地路径
LOCAL_CLIP_PATH = "/home/jetson/jpy/models/clip-vit-base-patch32"
ONLINE_REPO_ID = "openai/clip-vit-base-patch32"

# --- [关键配置] 泛化性强的工业/巡检负向提示词 ---
# 包含：图像质量差、无意义背景、机器人自身遮挡、以及"一切正常"的概念
DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, pixelated, noise, distortion, "  # 画质问题
    "normal background, safe environment, empty room, clean floor, "  # 正常/无事发生
    "robot parts, ego vehicle, wall, ceiling, sky, "  # 无效视角
    "text overlay, watermark"
)

class AKSScorer:
    def __init__(self, prompt: str, negative_prompt: str = DEFAULT_NEGATIVE_PROMPT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. 加载模型
        model_path = LOCAL_CLIP_PATH if os.path.exists(LOCAL_CLIP_PATH) else ONLINE_REPO_ID
        print(f"[AKS] Loading CLIP from: {model_path}")

        try:
            self.model = CLIPModel.from_pretrained(model_path).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(model_path)
            # [核心加速 1] 移动到 GPU 并转换为 FP16 (如果设备支持)
            if self.device == "cuda":
                self.model.half() 
                print("[AKS] FP16 Precision Enabled.")
        except Exception as e:
            print(f"[AKS] Error: {e}")
            raise e

        # 2. 处理 Prompt
        self.target_text = prompt
        self.negative_text = negative_prompt

        print(f"[AKS] 🟢 Positive Target: '{self.target_text}'")
        print(f"[AKS] 🔴 Negative Filter: '{self.negative_text}'")

        # 3. 预计算文本特征
        with torch.no_grad():
            # 批量编码 [Positive, Negative]
            texts = [self.target_text, self.negative_text]
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            # [核心加速 2] 文本输入也转换为 FP16 (如果模型是 FP16)
            if self.device == "cuda":
                inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
            text_feats = self.model.get_text_features(**inputs)
            text_feats = F.normalize(text_feats, dim=-1)
            
            self.pos_feat = text_feats[0:1] # (1, D)
            self.neg_feat = text_feats[1:2] # (1, D)

        self.last_key_feat = None 
    # --- [新增方法] 动态更新提示词 ---
    def update_prompt(self, new_prompt: str, new_negative_prompt: str = None):
        """
        运行时动态更新 AKS 的搜索目标，并重新计算文本特征。
        """
        # 如果提示词没变，直接返回
        if new_prompt == self.target_text:
            return

        self.target_text = new_prompt
        if new_negative_prompt:
            self.negative_text = new_negative_prompt
        
        print(f"[AKS Dynamic] 🔄 Updating Targets to: '{self.target_text}'")
        
        # 重新计算文本特征 (逻辑与 __init__ 中一致)
        with torch.no_grad():
            texts = [self.target_text, self.negative_text]
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            
            # FP16 兼容处理
            if self.device == "cuda":
                inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
            
            text_feats = self.model.get_text_features(**inputs)
            text_feats = F.normalize(text_feats, dim=-1)
            
            self.pos_feat = text_feats[0:1]
            self.neg_feat = text_feats[1:2]
            
    def extract_frame_feature(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # 简单做个 Resize 保证速度，虽然 processor 也会做
        frame_rgb = cv2.resize(frame_rgb, (224, 224))
        inputs = self.processor(images=frame_rgb, return_tensors="pt").to(self.device)
        # [核心加速 3] 图像输入转换为 FP16
        if self.device == "cuda":
            # 只需要将像素值张量转换为半精度
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            feat = self.model.get_image_features(**inputs)
            feat = F.normalize(feat, dim=-1)
        return feat

    def compute(self, frame_bgr):
        feat = self.extract_frame_feature(frame_bgr)

        # Cosine Similarity
        pos_score = (feat @ self.pos_feat.T).item()
        neg_score = (feat @ self.neg_feat.T).item()

        # --- [核心公式] ---
        # 如果画面跟"正常/模糊/背景"很像 (Neg高)，就大幅扣分
        # 0.25 是惩罚系数，可根据误报率调整 (0.2 ~ 0.4)
        final_score = pos_score - (0.25 * neg_score)

        return final_score, feat