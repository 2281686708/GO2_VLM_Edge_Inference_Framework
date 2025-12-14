# agent/mllm_service/service.py
"""Wrapper around the real Qwen2.5-VL model deployment."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Union
import base64

try:  # Optional heavy dependency; mocked in most unit tests.
    import torch
except Exception:
    torch = None  # type: ignore

# Optional heavy deps are imported lazily.
try:
    from modelscope import snapshot_download
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    _TRANSFORMERS_AVAILABLE = True
except Exception:
    snapshot_download = None  # type: ignore
    process_vision_info = None  # type: ignore
    AutoProcessor = None  # type: ignore
    Qwen2_5_VLForConditionalGeneration = None  # type: ignore
    _TRANSFORMERS_AVAILABLE = False


class QwenVLService:
    """Thin wrapper around the actual Qwen2.5-VL 3B Instruct checkpoint."""

    def __init__(
        self,
        # 指向你的 AWQ 本地路径
        model_repo: str = "/home/jetson/jpy/Qwen_quan/Qwen2.5-VL-3B-Instruct-AWQ-Int4",
        download_with_modelscope: bool = False,
        max_tokens: int = 128,
    ) -> None:
        if torch is None:
            raise ImportError("torch is required. pip install torch.")
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers/qwen_vl_utils are required.")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 解析路径
        model_path = model_repo
        if not Path(model_path).exists() and download_with_modelscope:
             model_path = self._resolve_model_path(model_repo, download_with_modelscope)
        
        print(f"[QwenVLService] Loading AWQ Int4 model from {model_path}...")

        # AWQ 模型配置
        dtype = torch.float16
        model_kwargs = {"torch_dtype": dtype}
        if self.device.type == "cuda":
            model_kwargs["device_map"] = "auto"
            model_kwargs["attn_implementation"] = "flash_attention_2"
            
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, **model_kwargs
        )
        
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.max_tokens = max_tokens

    def infer(self, prompt: str, images: Sequence[Union[Path, bytes]]) -> Dict[str, str]:
        messages = [
            {
                "role": "user",
                "content": self._build_message_content(prompt, images),
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False, # 确定性解码，速度最快
                num_beams=1,
            )
        
        trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
        ]
        answer = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        # 简单模拟一个 plan，实际逻辑由 Agent 决定
        plan = "call:detect -> call:robot"
        return {"answer": answer.strip(), "plan": plan}
    
    # ... (在 infer 方法下面添加) ...

    def expand_prompt(self, abstract_prompt: str) -> str:
        """
        [优化版] 强制将抽象指令转换为具体的视觉对象列表 (包含中英文)。
        """
        # 关键修改：明确要求模型输出英文词及其对应的中文翻译
        system_instruction = (
            "You are a visual translator for a robot. "
            "Your job is to translate an abstract visual query into a short, concise list of concrete, visible objects. "
            "For each concept, you MUST output the English term followed immediately by its Chinese translation. "
            "Output ONLY 5 core pairs of keywords separated by commas. " # <--- 关键修改
            "The format must be: English term, Chinese term, English term, Chinese term, ... "
            "Do NOT explain. Do NOT repeat the input. "
            
            "Examples:\n"
            "Input: 'Check for fire hazards'\n"
            "Output: fire, 火灾, flames, 火苗, smoke, 烟雾, sparks, 火花, burning object, 燃烧物\n\n"
            
            "Input: 'help me find fire extinguisher'\n"
            "Output: fire extinguisher, 灭火器, fire hydrant, 消防栓, fire alarm, 火警警报器, fire hose, 消防水带, exit sign, 出口标志\n\n" # <--- 示例也应更精简
            
            "Input: 'help me find sofa'\n"
            "Output: sofa, 沙发, couch, 长椅, cushion, 靠垫, soft chair, 软椅, furniture, 家具\n\n" # <--- 示例也应更精简
            
            "Input: 'Check for safety hazard'\n"
            "Output: fire, 火焰, smoke, 烟雾, water puddle, 水坑, exposed wire, 裸露的电线, overcrowding, 人群拥挤\n\n"
            # ... (删除长句示例，如 "living room furniture" 或 "comfortable seat")
        )
    
        user_content = f"Input: '{abstract_prompt}'\nOutput:"
    
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=None, 
            videos=None,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=80, # 增加 token 数量，确保包含中英文翻译
                do_sample=False, 
                temperature=0.1,  
            )
            
        trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
        ]
        expanded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        # 再次清洗
        expanded = expanded.replace("Output:", "").strip()
        return expanded

    def _resolve_model_path(self, repo: str, allow_download: bool) -> str:
        repo_path = Path(repo)
        if repo_path.exists():
            return str(repo_path)
        if not allow_download:
            raise FileNotFoundError(
                f"Model path {repo} not found and download disabled."
            )
        if snapshot_download is None:
            raise ImportError("modelscope is required to download Qwen checkpoints")
        return snapshot_download(repo)

    def _build_message_content(
        self, prompt: str, images: Sequence[Union[Path, bytes]]
    ) -> List[Dict[str, str]]:
        """
        根据 VLM 期望的格式（路径字符串或 Base64 编码的 bytes）构建消息内容。
        """
        content: List[Dict[str, str]] = []
        
        for item in images:
            if isinstance(item, bytes):
                # 字节流 -> Base64
                encoded_string = base64.b64encode(item).decode('utf-8')
                base64_url = f"data:image/jpeg;base64,{encoded_string}"
                content.append({"type": "image", "image": base64_url})
            elif isinstance(item, Path):
                # 文件路径
                content.append({"type": "image", "image": str(item)})
            elif isinstance(item, str):
                 content.append({"type": "image", "image": item})
        
        content.append({"type": "text", "text": prompt})
        return content

__all__ = ["QwenVLService"]