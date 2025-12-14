"""ReAct-style agent that ties the perception layer to the robot."""
from __future__ import annotations

import itertools
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

from agent.mllm_service.service import QwenVLService
from agent.tools.detection_task0 import DetectionTool
from agent.tools.retrieval_task0 import RetrievalTool
from agent.tools.robot import RobotTool
from agent.tools.target_matcher_task0 import TargetMatcher
from memory.memory_service_task0 import MemoryService
from memory.schemas_task0 import EventClip, WorkingMemoryEntry
from robot.go2_client import Go2Client
import re

# 提前导入 VLMWorker
try:
    from agent.vlm_worker_task0 import VLMWorker 
except ImportError:
    if TYPE_CHECKING:
        from agent.vlm_worker_task0 import VLMWorker

def _parse_conf_from_meta(meta_str: str) -> float:
    """
    从类似 'label (conf=0.92)' 的字符串中尝试解析 conf 值。
    如果解析失败返回 0.5 作为默认值。
    """
    if not meta_str:
        return 0.5
    m = re.search(r"conf\s*=\s*([0-9]*\.?[0-9]+)", meta_str)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return 0.5
    return 0.5

@dataclass(order=True)
class PrioritizedEvent:
    priority: float
    order: int
    event: EventClip = field(compare=False)


class RealtimeAgent:
    def __init__(
        self,
        memory_service: MemoryService,
        model_service: QwenVLService,
        max_observations: int = 4,
        target_text: str | None = None,
        target_matcher: TargetMatcher | None = None,
    ) -> None:
        self.memory = memory_service
        self.model = model_service
        self.detection = DetectionTool()
        self.robot = RobotTool(Go2Client())
        self.retrieval = RetrievalTool(memory_service)
        self.working_buffer: Deque[WorkingMemoryEntry] = deque(maxlen=32)
        self.priority_buffer: List[WorkingMemoryEntry] = []
        self._counter = itertools.count()
        self._queue_counter = itertools.count()
        self.max_observations = max_observations
        self.target_text = target_text
        self.target_matcher = target_matcher
        self._event_queue: "queue.PriorityQueue[PrioritizedEvent]" = queue.PriorityQueue()
        # --- [新增] VLM 任务队列和 Worker ---
        self._vlm_queue: "queue.Queue[EventClip]" = queue.Queue(maxsize=6) # 限制队列大小，防止内存占用过高
        self._stop_vlm_worker = threading.Event() 
        
        self.vlm_worker = VLMWorker(
            input_queue=self._vlm_queue,
            agent_ref=self, 
            stop_event=self._stop_vlm_worker,
        )
        self.vlm_worker.start()
        print("[RealtimeAgent] VLM Worker started for MLLM inference.")
        # -------------------------------------
        self._stop_worker = threading.Event()
        self._is_processing = False  # <--- [新增] 忙碌标志
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    # --- Public APIs ---

    def handle_event(self, event: EventClip) -> Dict[str, str]:
        """Synchronous processing for tests and simple use-cases."""
        return self._process_event(event)

    def submit_event(self, event: EventClip) -> None:
        """Enqueue an event for asynchronous processing by the worker thread."""
        priority = 1.0
        if self.target_matcher:
            # Quick pre-score to prioritize likely target events
            matched, _, score = self.target_matcher.match_event(event)
            event.attributes["pre_target_similarity"] = score
            event.attributes["pre_target_matched"] = 1.0 if matched else 0.0
            # Higher similarity -> lower priority value (processed earlier)
            priority = 1.0 - float(score)
        order = next(self._queue_counter)
        self._event_queue.put(PrioritizedEvent(priority, order, event))

    def wait_until_idle(self, timeout: Optional[float] = None) -> None:
        """Block until the queue appears empty or timeout expires."""
        # Simple polling; avoids requiring queue.task_done bookkeeping.
        import time

        start = time.time()
        # while not self._event_queue.empty():
        #     if timeout is not None and (time.time() - start) > timeout:
        #         break
        #     time.sleep(0.05)
        # [修改] 等待 Agent 的事件队列 和 VLM 任务队列 都清空/不忙
        while not self._event_queue.empty() or self._is_processing or not self._vlm_queue.empty():
            if timeout is not None and (time.time() - start) > timeout:
                break
            time.sleep(0.1)

    def close(self) -> None:
        """Signal all workers to stop and wait for them."""
        # 1. 停止 VLM Worker
        self._stop_vlm_worker.set() 
        if self.vlm_worker.is_alive():
            self.vlm_worker.join(timeout=15.0)
            
        # 2. 停止 Agent Worker
        self._stop_worker.set()
        if self._worker.is_alive():
            self._worker.join(timeout=15.0)

    # --- Internal processing ---

    def _worker_loop(self) -> None:
        """Agent Worker (Producer): 接收事件并将其预处理为 VLM 任务。"""
        while not self._stop_worker.is_set():
            try:
                item: PrioritizedEvent = self._event_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._is_processing = True
            try:
                # 异步模式：将任务推入 VLM 队列
                self._submit_vlm_task(item.event) 
            except Exception as exc: 
                print(f"[RealtimeAgent] worker error on VLM submission for {item.event.clip_id}: {exc}")
            finally:
                self._event_queue.task_done()
                self._is_processing = False
                
    def _submit_vlm_task(self, event: EventClip) -> None:
        """收集 VLM 推理所需的数据，并将任务推入 VLM 队列。"""
        # 1. 目标匹配 (快速操作)
        similarity: float | None = None
        matched = True
        
        if self.target_matcher:
            # 使用原有的 target_matcher 逻辑
            matched, best_path, score = self.target_matcher.match_event(event)
            event.attributes["target_similarity"] = score
            similarity = score
        
        # 2. Token 筛选 (保留原有的核心逻辑)
        tokens: List[Tuple[bytes, str, float]] = [] 
        for cframe in event.compressed_tokens:
            for roi_bytes, roi_meta in zip(cframe.rois_bytes, cframe.rois_metadata):
                conf = _parse_conf_from_meta(roi_meta)
                score = conf 
                tokens.append((roi_bytes, roi_meta, score))

        tokens.sort(key=lambda t: t[2], reverse=True)
        selected = tokens[: self.max_observations]

        # 3. 构建 VLM 输入
        image_list: List[bytes] = [t[0] for t in selected] # <--- 传递 ROI 字节流
        metadata_list: List[str] = [f"Token {i}: {t[1]}" for i, t in enumerate(selected)]
        
        # 4. 构建 Prompt 和 Metadata
        prompt = self._build_prompt_with_tokens(event, metadata_list)
        metadata = self._build_metadata(event, matched, similarity)

        # 5. [核心] 将 VLM 任务所需的所有数据存储到 EventClip 的 attributes 中
        event.attributes["_vlm_image_list"] = image_list 
        event.attributes["_vlm_prompt"] = prompt
        event.attributes["_vlm_metadata"] = metadata
        
        # 6. 提交任务到 VLM 队列
        try:
            self._vlm_queue.put_nowait(event)
            print(f"[Agent Worker] Event {event.clip_id} submitted to VLM queue.")
        except queue.Full:
            print(f"[Agent Warning] VLM queue full. Event {event.clip_id} dropped.")

    def _process_event_sync(self, event: EventClip) -> Dict[str, str]:
        """
        同步模式下的事件处理（阻塞）。
        此方法执行原 _process_event 的全部逻辑，用于 handle_event。
        """
        
        # 1. 目标匹配和 Token 筛选（与 _submit_vlm_task 相同的前半部分）
        evidence_paths: List[str] = []
        similarity: float | None = None
        matched = True
        
        if self.target_matcher:
            matched, best_path, score = self.target_matcher.match_event(event)
            event.attributes["target_similarity"] = score
            similarity = score
        
        tokens: List[Tuple[bytes, str, float]] = [] 
        for cframe in event.compressed_tokens:
            for roi_bytes, roi_meta in zip(cframe.rois_bytes, cframe.rois_metadata):
                conf = _parse_conf_from_meta(roi_meta)
                score = conf 
                tokens.append((roi_bytes, roi_meta, score))

        tokens.sort(key=lambda t: t[2], reverse=True)
        selected = tokens[: self.max_observations]
        image_list: List[bytes] = [t[0] for t in selected]
        metadata_list: List[str] = [f"Token {i}: {t[1]}" for i, t in enumerate(selected)]

        prompt = self._build_prompt_with_tokens(event, metadata_list)
        metadata = self._build_metadata(event, matched, similarity)
        # 为同步模式记录 evidence_paths
        evidence_paths.extend([f"Compressed Token {i+1}" for i in range(len(image_list))])


        # 2. 执行耗时的 VLM 推理 (阻塞)
        response = self.model.infer(prompt, image_list) 
        
        # 3. 解析 (接收 3 个返回值)
        summary, box, detected_text = self._parse_model_response(response["answer"])
        
        if box:
            metadata["qwen_box"] = ",".join(f"{coord:.4f}" for coord in box)
        if detected_text != "None":
            metadata["detected_text"] = detected_text
            
        # 4. 决策 (传入 box)
        action = self._select_action(summary, box)
        
        self.robot(action)
        
        entry = self._record_entry(
            event,
            summary,
            action,
            [response.get("plan", ""), "robot"],
            evidence_paths,
            metadata,
        )
        # 5. 触发告警检查
        self._check_and_alert(entry)
        # [修改点结束]
        
        return {"summary": summary, "action": action}
    
    def answer_query(self, question: str) -> str:
        context = self.retrieval(question)
        joined = " | ".join(context)
        return f"Q:{question}\nContext:{joined}" if joined else f"Q:{question}\nNo context"

    def _select_action(self, summary: str, box: Optional[Tuple[float, float, float, float]] = None) -> str:
        """
        [修改 V10] 混合导航逻辑：确保文字发现是最高行动优先级 (stop)。
        """
        # A. 确定 VLM 语义上是否“找到”
        is_found_semantically = "STATUS: FOUND" in summary
        is_text_found_in_summary = "detected_text" in summary # 检查 _parse_model_response 是否写入了检测到的文本
        
        # --- 导航参数设定 ---
        CENTER_TOLERANCE = 0.15          
        CLOSE_ENOUGH_HEIGHT = 0.40       

        # 1. 没有找到 -> ignore/scan
        if not is_found_semantically:
            return "scan" 
            
        # 此时：VLM 语义上已确认找到。
        
        # 2. 【最高优先级】文字发现：如果 VLM 确认了文字，立即停止，进行检查和记录。
        if is_text_found_in_summary:
             return "stop"
             
        # 3. Box 存在 -> 执行精确的几何判断
        if box and box != (0.0, 0.0, 0.0, 0.0) and box != (0.0, 0.0, 1.0, 1.0):
            
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            height_ratio = y2 - y1

            # 3a. 目标太小 -> forward
            if height_ratio < CLOSE_ENOUGH_HEIGHT:
                return "forward"
            
            # 3b. 目标近且在右侧 -> turn right
            if center_x > (0.5 + CENTER_TOLERANCE):
                return "turn_right"

            # 3c. 目标近且在左侧 -> turn left
            elif center_x < (0.5 - CENTER_TOLERANCE):
                return "turn_left"
            
            # 3d. 目标近且在正前方 -> stop
            else:
                return "stop"

        # 4. Box 缺失 (VLM 无法定位) -> 使用 Summary 描述进行粗略行动
        else:
            lower_summary = summary.lower()
            
            # 语义位置调整：
            if "left" in lower_summary:
                return "turn_left"
            elif "right" in lower_summary:
                return "turn_right"
            elif "center" in lower_summary or "middle" in lower_summary or "near" in lower_summary: # 增加 near 匹配
                # 语义上说在中间或附近，尝试前进逼近
                return "forward"
            
            # 语义找到但无任何位置信息 (最坏情况)，停止等待下一轮或拍照
            return "stop"
    def _priority(self, summary: str) -> float:
        if "warning" in summary.lower():
            return 1.0
        return 0.3

    def  _build_legacy_prompt(self, event: EventClip) -> str:
        base = (
            f"Summarize event {event.clip_id} with {len(event.tracks)} detections. "
            "Respond using the following format:\n"
            "SUMMARY: <concise Chinese description>\n"
            "BOX: x1,y1,x2,y2  # normalized coordinates (0-1) of the longest-haired white-shirt girl.\n"
            "If the target is absent, still describe the scene and set BOX to 0,0,1,1."
        )
        if self.target_text:
            base += f" Target description: {self.target_text}."
        return base

    def _build_prompt_with_tokens(self, event: EventClip, metadata_list: List[str]) -> str:
        """
        [修改 V8] 强制定位描述 Prompt：要求 VLM 在 Summary 中描述目标在画面中的大致位置。
        """
        # 提取当前检测到的物体列表
        detected_objs = ", ".join(sorted(list(set([t.label for t in event.tracks if t.label]))))
        
        # 组合 tokens 列表
        tokens_summary = '; '.join(metadata_list)
        
        base = (
            f"Role: Image Analyst. Target: '{self.target_text}'.\n"
            f"Data Summary:\n"
            f"- Auto-Detected Objects: {detected_objs if detected_objs else 'None'}\n"
            f"- Focused Vision Tokens: {tokens_summary if tokens_summary else 'None'}\n"
            
            f"\n**INSTRUCTION**:\n"
            f"1. Summarize the scene and **describe the approximate position** of the target (e.g., 'Target is visible in the top-right corner' or 'Target not found') in ONE concise sentence (max 25 words).\n"
            f"2. You MUST provide the Bounding Box if the target is found.\n"
            
            f"\n**OUTPUT FORMAT (Strict)**:\n"
            f"SUMMARY: <Your single sentence summary, including position description.>\n"
            f"STATUS: <FOUND | NOT_FOUND>\n"
            f"BOX: <x1,y1,x2,y2> (normalized coords 0-1. Use 0,0,0,0 if NOT_FOUND)\n"
            f"TEXT: <Detected text related to target, or 'None'>\n"
        )
        return base

    def _parse_model_response(self, text: str) -> Tuple[str, Optional[Tuple[float, float, float, float]], str]:
        """
        [修改 V6] 强制降级逻辑：如果 VLM 在 SUMMARY 中确认找到，即使没有 BOX，也将其视为 FOUND。
        
        返回: (summary, box, detected_text)
        """
        text = text.strip()
        summary = "No detailed summary provided by VLM." 
        box = None
        detected_text = "None"
        status_line = ""
        
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith("SUMMARY:"):
                summary = line.replace("SUMMARY:", "").strip()
            elif line.startswith("STATUS:"):
                status_line = line
            elif line.startswith("BOX:"):
                box_str = line.replace("BOX:", "").strip()
                box = self._parse_box(box_str)
            elif line.startswith("TEXT:"):
                detected_text = line.replace("TEXT:", "").strip()
        
        # --- 核心修复逻辑：Box 错误/缺失处理 ---
        # 1. 如果 coordinates 全是 0 或 [0,0,1,1] 且 STATUS 不是 FOUND，视为 None
        is_found_in_status = "STATUS: FOUND" in status_line
        if box == (0.0, 0.0, 0.0, 0.0) or (box == (0.0, 0.0, 1.0, 1.0) and not is_found_in_status):
            box = None
            
        # --- 强制 FOUND 逻辑 (引入否定词检查) ---
        target_name = self.target_text # 例如 "sofa"
        is_text_explicitly_found = detected_text != "None" and len(detected_text) > 1
        is_found_in_status = "STATUS: FOUND" in status_line
        
        # 定义常见否定词列表
        negation_words = ['no', 'not', 'none', 'without', 'absence', 'barely', 'missed']
        
        # 提取目标核心词汇，并构建 OR 模式
        core_keywords = target_name.lower().split() 
        match_keywords = '|'.join(core_keywords) # 例如 "sofa|couch"

        # 检查 Summary 是否提到目标核心词汇
        summary_lower = summary.lower()
        is_target_keyword_present = re.search(match_keywords, summary_lower) is not None
        
        # ----------------------------------------------------
        
        # 1. 检查是否存在否定词
        is_negated = False
        if is_target_keyword_present:
            # 遍历 Summary 中的目标关键词，检查其周围是否存在否定词
            for keyword in core_keywords:
                # 寻找目标关键词的位置
                match = re.search(r'\b' + keyword + r'\b', summary_lower)
                if match:
                    start_index = max(0, match.start() - 20) # 在关键词前20个字符内检查
                    context = summary_lower[start_index : match.end() + 20] # 检查关键词前后20个字符
                    
                    if any(neg in context for neg in negation_words):
                        is_negated = True
                        break # 发现否定词，跳出循环

        # ----------------------------------------------------

        if is_text_explicitly_found:
            # 优先级 1: 如果发现文字，最高优先级标记 FOUND (文字识别一般不会有否定)
            summary = "STATUS: FOUND | TEXT_DETECTED | " + summary 
            print(f"[VLM Override] TEXT found ({detected_text}), forcing STATUS: FOUND.")
        
        elif is_target_keyword_present and not is_found_in_status and not is_negated:
            # 优先级 2: 如果提到核心词汇，且没有被 VLM 否定，且状态不是 FOUND，强制 FOUND
            summary = "STATUS: FOUND | " + summary 
            print(f"[VLM Override] SUMMARY confirms target keywords, and NOT negated, forcing STATUS: FOUND.")


        return summary, box, detected_text
    def _parse_box(self, text: str) -> Optional[Tuple[float, float, float, float]]:
        try:
            raw = text.strip().splitlines()[0]
            nums = [float(part.strip()) for part in raw.split(",")[:4]]
            if len(nums) == 4:
                return tuple(max(0.0, min(1.0, n)) for n in nums)  # type: ignore[return-value]
        except Exception:
            return None
        return None

    def _record_entry(
        self,
        event: EventClip,
        summary: str,
        action: str,
        plan: List[str],
        evidence_paths: List[str],
        metadata: Dict[str, str],
    ) -> WorkingMemoryEntry:
        seq = next(self._counter)
        entry = WorkingMemoryEntry(
            entry_id=f"mem_{seq}",
            sequence_id=seq,
            event_ref=event.clip_id,
            summary=summary,
            tool_calls=plan,
            robot_action=action,
            priority=self._priority(summary),
            evidence_paths=evidence_paths,
            metadata=metadata,
        )
        self.memory.append_working_memory(entry)
        self.memory.ingest_event_memory(event, entry)
        self.working_buffer.append(entry)
        if entry.priority > 0.5:
            self.priority_buffer.append(entry)
        return entry

    def _build_metadata(
        self,
        event: EventClip,
        matched: bool,
        similarity: float | None,
    ) -> Dict[str, str]:
        metadata: Dict[str, str] = {
            "event_type": event.event_type,
            "start_time": event.start_time.isoformat(),
            "end_time": event.end_time.isoformat(),
        }
        if self.target_text:
            metadata["target_description"] = self.target_text
            metadata["target_status"] = "matched" if matched else "missed"
            if similarity is not None:
                metadata["target_similarity"] = f"{similarity:.2f}"
        if self.target_matcher:
            metadata["target_image"] = str(self.target_matcher.target_image)
        for key, value in event.attributes.items():
            metadata[key] = str(value)
        return metadata
    
    # agent/realtime_agent.py (新增方法)
    def _is_summary_relevant(self, entry: WorkingMemoryEntry) -> bool:
        """
        检查 VLM 摘要是否确认目标的“存在”，通过优先检查 VLM 的全局否定结论。
        
        该方法具有普适性，适用于各种目标 (沙发、消防柱等)。
        """
        summary = entry.summary or ""
        # 注意：这里我们使用 self.target_prompt 可能会更直接，但使用 entry.metadata["prompt"]
        # 保证了我们使用的是 VLM 实际处理的那个 prompt。
        target_prompt = entry.metadata.get("prompt") or ""  
        
        if not summary or not target_prompt:
            return False

        summary = summary.lower()
        
        # 1. 动态提取核心中英文名词/概念列表 (逻辑来自您提供的 ReportAgent 代码)
        expanded_parts = target_prompt.lower().split(',')
        
        # 跳过指令部分 (expanded_parts[0])，提取后续所有名词/概念作为关键概念
        key_concepts = [
            part.strip() 
            for part in expanded_parts[1:] 
            if len(part.strip()) > 2
        ]
        
        if not key_concepts and expanded_parts:
            last_word = expanded_parts[0].strip().split()[-1]
            if len(last_word) > 2:
                key_concepts.append(last_word)

        if not key_concepts:
            return False

        # --- 2. 全局否定检查 (普适性模板 - 中英文) ---
        universal_denial_phrases = [
            "没有找到与任务目标",          
            "没有发现与“帮助我找到",       
            "没有发现与目标任务相关的内容", 
            "没有明显的",                     
            "未找到相关内容",
            "没有找到", 
            "未发现",
            "不包含",
            "没有看到",
            # 英文通用否定模板
            "not found",
            "no target",
            "not detect",
            "no relevant",
            "not see",
            "no obvious",
            "none detected",
            "no visible",
        ]
        
        # 只要摘要中包含任一全局否定短语，即使它之前描述了目标，也视为任务未成功确认。
        for denial in universal_denial_phrases:
            if denial in summary:
                return False 
        
        # --- 3. 肯定判断 ---
        # 如果没有找到全局否定短语，并且 VLM 摘要中提到了任一个核心概念，则认为目标存在。
        for concept in key_concepts:
            if concept in summary:
                return True
                
        return False


    def _check_and_alert(self, entry: WorkingMemoryEntry) -> None:
        """
        [修改 V3] 综合状态判断 (防止 AKS 误报，文字发现为最高权重)。
        只要满足以下任一条件，即视为 TARGET FOUND：
        1. VLM 明确返回 STATUS: FOUND AND AKS (TargetMatcher) 匹配成功 (防止 AKS 误报)
        2. VLM 提取到了具体的 TEXT 内容 (强证据，无需二次确认)
        """
        from datetime import datetime
        
        # 1. VLM 状态确认 (VLM 认为找到了目标)
        is_vlm_found = "STATUS: FOUND" in (entry.summary or "")
        
        # 2. 文字确认 (最强证据)
        # 注意：这里我们信任 VLM 返回的 TEXT，只要长度大于 1 且不为 'None' 就视为找到了
        detected_text = entry.metadata.get("detected_text", "None")
        is_text_found = detected_text != "None" and len(detected_text) > 1
        
        # 3. AKS 图像特征确认
        is_aks_matched = entry.metadata.get("target_status") == "matched"
        
        # --- 最终判定逻辑： (VLM AND AKS) OR (Text Found) ---
        
        # A. 图像特征 + 语义双重确认 (防误报)
        is_image_confirmed = is_vlm_found and is_aks_matched
        
        # B. 最终状态判定
        if is_image_confirmed or is_text_found:
            entry.metadata["status"] = "TARGET FOUND"
            
            # --- 实时控制台告警 ---
            # 简化触发源显示，增加准确性
            trigger_source = []
            if is_text_found:
                trigger_source.append("[文字]")
            if is_image_confirmed:
                trigger_source.append("[图像双重确认]")
            
            print("\n" + "="*60)
            print("!!! 🚨 TARGET ALERT 目标发现 !!!")
            print(f"时间: {datetime.now().strftime('%H:%M:%S')}")
            print(f"触发源: {' AND '.join(trigger_source)}")
            print(f"识别文字: {detected_text}")
            print(f"建议动作: {entry.robot_action}")
            print("="*60 + "\n")
            
        else:
            entry.metadata["status"] = "CHECKING"