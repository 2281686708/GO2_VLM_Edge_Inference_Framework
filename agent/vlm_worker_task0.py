# 文件: /home/jetson/jpy/GO2_VLM/agent/vlm_worker.py

"""
Modified VLMWorker to support deterministic navigation logic.
依赖前提：RealtimeAgent 中的 _parse_model_response 返回 (summary, box, text)，且 _select_action 接受 (summary, box)。
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Dict, List, TYPE_CHECKING
from memory.schemas_task0 import EventClip
# re 模块不再需要用于提取 ACTION，但保留以防万一需要解析其他
import re 

# 避免循环依赖
if TYPE_CHECKING:
    from agent.realtime_agent_task0 import RealtimeAgent 

class VLMWorker(threading.Thread):
    """
    负责在后台线程中执行耗时的 VLM 推理任务。
    """
    def __init__(self, 
                 input_queue: queue.Queue, 
                 agent_ref: 'RealtimeAgent', 
                 stop_event: threading.Event):
        
        super().__init__()
        self.input_queue = input_queue
        self.agent_ref = agent_ref 
        self.stop_event = stop_event
        self.daemon = True 
        
        # 缓存 Agent 的核心组件
        self.model = agent_ref.model
        self.robot = agent_ref.robot
        
        # 绑定 Agent 中的逻辑方法
        self._select_action = agent_ref._select_action
        self._parse_model_response = agent_ref._parse_model_response
        self._record_entry = agent_ref._record_entry
        
        print("[VLM Worker] VLM Worker Initialized.")

    def run(self):
        print("[VLM Worker] Starting background VLM processing loop.")
        while not self.stop_event.is_set():
            event_clip: EventClip | None = None
            try:
                # 阻塞式获取任务
                event_clip = self.input_queue.get(timeout=0.2)
                
                # --- [VLM 推理区域] ---
                start_time = time.time()
                
                # 获取 Prompt 和 图片
                prompt: str = event_clip.attributes.get("_vlm_prompt", "Summarize scene.")
                image_list: List[bytes] = event_clip.attributes.get("_vlm_image_list", [])
                metadata: Dict[str, str] = event_clip.attributes.get("_vlm_metadata", {})
                
                print(f"[VLM Worker] Analyzing event {event_clip.clip_id} with {len(image_list)} tokens...")
                
                # 1. 运行 VLM 推理
                response = self.model.infer(prompt, image_list)

                end_time = time.time()
                latency = end_time - start_time
                
                # 2. 解析 VLM 结果 (关键修改点)
                # 即使 RealtimeAgent._parse_model_response 还未修改，这里如果解包失败会报错
                # 请务必确保 Agent 端返回的是 3 个值: summary, box, text
                try:
                    summary, box, detected_text = self._parse_model_response(response["answer"])
                except ValueError:
                    # 兼容旧代码防崩：如果只返回了 2 个值
                    parsed = self._parse_model_response(response["answer"])
                    summary = parsed[0]
                    box = parsed[1]
                    detected_text = "None"

                # 将识别到的文字写入 metadata，这对于识别“文字标志”至关重要
                if detected_text and detected_text != "None":
                    metadata["detected_text"] = detected_text

                # 3. 确定动作 (逻辑移交 Python)
                # 不再依赖 VLM 输出 "ACTION: xxx"，而是根据 Box 计算
                # 如果 Box 存在且合理 -> 计算(Forward/Left/Right/Stop)
                # 如果 Box 不存在 -> Scan
                action = self._select_action(summary, box)
                
                # 4. 执行动作
                self.robot(action) 
                
                # 5. 准备记录数据
                if box:
                    metadata["qwen_box"] = ",".join(f"{coord:.4f}" for coord in box)
                    
                metadata["vlm_latency_ms"] = f"{latency*1000:.1f}"
                metadata["vlm_raw_response"] = response["answer"][:50].replace('\n', ' ') # 记录简要原始输出
                
                evidence_paths: List[str] = [f"Compressed Token {i+1}" for i in range(len(image_list))]

                # 6. 记录到记忆
                new_entry = self._record_entry(
                    event=event_clip,
                    summary=summary,
                    action=action,
                    plan=[f"Python-Logic:{action}", "robot"], # 明确标示这是 Python 算出来的
                    evidence_paths=evidence_paths, 
                    metadata=metadata,
                )
                
                # 7. 实时告警
                # 这里的 _check_and_alert 会读取 metadata["detected_text"] 来判断是否命中文字
                self.agent_ref._check_and_alert(new_entry) 
                
                print(f"[VLM Worker] Event {event_clip.clip_id} processed. Latency: {latency:.2f}s. Action: {action}")
                
                self.input_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                event_id = event_clip.clip_id if event_clip else 'unknown event'
                print(f"[VLM Worker] Error processing {event_id}: {e}")
                import traceback
                traceback.print_exc()
                if event_clip:
                    self.input_queue.task_done() 
        
        print("[VLM Worker] Background processing stopped.")
    # def run(self):
    #     print("[VLM Worker] Starting background VLM processing loop.")
    #     while not self.stop_event.is_set():
    #         event_clip: EventClip | None = None
    #         try:
    #             # 阻塞式获取任务，超时 0.2s 以便检查 stop_event
    #             event_clip = self.input_queue.get(timeout=0.2)
                
    #             # --- [VLM 推理区域]：耗时操作 ---
    #             start_time = time.time()
                
    #             # 从 EventClip 的 attributes 中获取 Agent Worker 准备好的数据
    #             prompt: str = event_clip.attributes.get("_vlm_prompt", "Summarize scene.")
    #             image_list: List[bytes] = event_clip.attributes.get("_vlm_image_list", [])
    #             metadata: Dict[str, str] = event_clip.attributes.get("_vlm_metadata", {})
                
    #             print(f"[VLM Worker] Analyzing event {event_clip.clip_id} with {len(image_list)} tokens...")
                
    #             # 1. 运行 VLM 推理 (传入 ROI 字节流)
    #             response = self.model.infer(prompt, image_list)

    #             end_time = time.time()
    #             latency = end_time - start_time
                
    #             # 2. 解析 VLM 结果
    #             summary, box = self._parse_model_response(response["answer"])
                
    #             # 3. 确定最终动作并执行
    #             action = self._select_action(summary)
    #             self.robot(action) # <--- 执行动作
                
    #             # 4. 准备记录数据
    #             if box:
    #                 metadata["qwen_box"] = ",".join(f"{coord:.4f}" for coord in box)
                    
    #             metadata["vlm_latency_ms"] = f"{latency*1000:.1f}"
                
    #             # 证据路径：重新生成，因为原路径在 Agent Worker 中被筛选
    #             evidence_paths: List[str] = [f"Compressed Token {i+1}" for i in range(len(image_list))]

    #             # 5. 记录到记忆 (调用 Agent 的内部方法)
    #             self._record_entry(
    #                 event=event_clip,
    #                 summary=summary,
    #                 action=action,
    #                 plan=[response.get("plan", "call:detect"), "robot"],
    #                 evidence_paths=evidence_paths, 
    #                 metadata=metadata,
    #             )
                
    #             print(f"[VLM Worker] Event {event_clip.clip_id} saved (VLM Latency: {latency:.2f}s). Action: {action}")
                
    #             self.input_queue.task_done()
                
    #         except queue.Empty:
    #             continue
    #         except Exception as e:
    #             # 捕获错误，并确保任务标记为完成
    #             event_id = event_clip.clip_id if event_clip else 'unknown event'
    #             print(f"[VLM Worker] An error occurred while processing {event_id}: {e}")
    #             if event_clip:
    #                 self.input_queue.task_done() 
        
    #     print("[VLM Worker] Background processing stopped.")
    # 文件: /home/jetson/jpy/GO2_VLM/agent/vlm_worker.py (修改 run 方法)