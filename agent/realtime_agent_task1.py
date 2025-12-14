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
from agent.tools.detection_task1 import DetectionTool
from agent.tools.retrieval_task1 import RetrievalTool
from agent.tools.robot import RobotTool
from agent.tools.target_matcher_task1 import TargetMatcher
from memory.memory_service_task1 import MemoryService
from memory.schemas_task1 import EventClip, WorkingMemoryEntry
from robot.go2_client import Go2Client
import re    

# 提前导入 VLMWorker
try:
    from agent.vlm_worker_task1 import VLMWorker 
except ImportError:
    if TYPE_CHECKING:
        from agent.vlm_worker_task1 import VLMWorker
        from video_processor.aks_scorer_task1 import AKSScorer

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
        aks_scorer: Optional['AKSScorer'] = None,  # [新增] 接收 AKS 实例
        max_observations: int = 2,
        target_text: str | None = None,
        target_matcher: TargetMatcher | None = None,
    ) -> None:
        self.memory = memory_service
        self.model = model_service
        self.aks_scorer = aks_scorer  # [新增] 保存引用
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
        # --- [新增] 安全巡检任务状态机 ---
        self.target_components = {
            "Fire Hydrant Cabinet": False, 
            "Exit Sign": False, 
            "Fire Alarm Call Point on wall": False 
        }
        self.all_targets_found = False
        # [初始化] 立即设置 AKS 搜索所有三个目标
        if self.aks_scorer:
            initial_targets = self._get_current_aks_targets()
            self.aks_scorer.update_prompt(initial_targets)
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
            
    # --- [新增] 动态生成剩余目标列表 ---
    def _get_current_aks_targets(self) -> str:
        """返回尚未找到的目标列表字符串，用于 AKS 搜索"""
        missing_targets = [name for name, found in self.target_components.items() if not found]
        
        if not missing_targets:
            # 任务完成，设置一个占位符防止 AKS 报错，或者设为 generic terms
            return "safety check complete"
        
        # 生成如: "Fire Hydrant, Exit Sign, Fire Alarm Call Point"
        return ", ".join(missing_targets)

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
            detected_text_match = re.search(r"TEXT:\s*(.*)", response["answer"], re.IGNORECASE)
            detected_text = detected_text_match.group(1).strip() if detected_text_match else "None"
        if detected_text != "None":
            metadata["detected_text"] = detected_text
            
        # 4. 决策 (使用 final_action)
        action = final_action
        
        self.robot(action)
        
        entry = self._record_entry(
            event,
            summary,
            action,
            [response.get("plan", ""), "robot"],
            evidence_paths,
            metadata,
            agent_status=final_status, # 🌟 关键修改：传入最终状态
        )
        # 5. 触发告警检查
        self._check_and_alert(entry)
        # [修改点结束]
        
        return {"summary": summary, "action": action}
    
    def answer_query(self, question: str) -> str:
        context = self.retrieval(question)
        joined = " | ".join(context)
        return f"Q:{question}\nContext:{joined}" if joined else f"Q:{question}\nNo context"

    # --- [修改] Action 决策 ---
    def _select_action(self, summary: str, box: ...) -> str:
        # 1. 任务全部完成 -> 永久停止/庆祝
        if self.all_targets_found:
            return "stop"
            
        # 2. 发现单个新目标 -> 暂时停止拍照/汇报
        if "STATUS: FOUND" in summary:
            return "stop"
            
        # 3. 未发现 -> 继续扫描
        return "scan"
    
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
        detected_objs = ", ".join(sorted(list(set([t.label for t in event.tracks if t.label]))))
        tokens_summary = '; '.join(metadata_list)

        # ------------------------------------------------------
        #  🔥 Step 1: 文字锚定关键 Token 识别 (保持不变)
        # ------------------------------------------------------
        anchor_map = {
            # 修正：'Fire Extinguisher' 更有区分度，但任务中似乎没有，这里沿用 Fire Hydrant Cabinet
            "Fire Hydrant Cabinet": ["hydrant", "消防栓", "灭火器", "CABINET"],
            "Fire Alarm Call Point on wall": ["alarm", "push", "pull", "fire button", "警报", "报警", "fire alarm"],
            "Exit Sign": ["exit", "出口", "emergency", "安全"] # 增加 Exit Sign 的锚点
        }

        detected_anchors = []
        for comp, anchors in anchor_map.items():
            if any(a.lower() in tokens_summary.lower() for a in anchors):
                detected_anchors.append(comp)

        # ------------------------------------------------------
        #  🔥 Step 2: 任务目标列表和视觉线索 (从原 Prompt 引入)
        # ------------------------------------------------------
        current_mission_str = self._get_current_aks_targets()
        targets_to_check = [name for name, found in self.target_components.items() if not found]
        visual_clues = {
            'Fire Hydrant Cabinet': 'Large red cabinet, usually near the floor.',
            'Exit Sign': 'Small green illuminated sign, usually high or low on the wall.',
            'Fire Alarm Call Point': 'Very small red pull station button, usually at eye level on the wall.'
        }
        targets_with_clues = []
        for target in targets_to_check:
            clue = visual_clues.get(target, target)
            targets_with_clues.append(f"'{target}' ({clue})")
        targets_to_check_str = ", ".join(targets_with_clues)
        
        # ------------------------------------------------------
        #  🔥 Step 3: 优先级规则和 Prompt 拼接 (结合新逻辑)
        # ------------------------------------------------------
        anchor_hint = " | ".join(detected_anchors) if detected_anchors else "None"
        
        # 结合任务目标，细化规则
        text_weight_rule = (
            "Text anchors detected → reduce confirmation threshold by 40%. "
            "If anchor matches visual + primary target ({current_mission_str}) is found → classify as HIGH PROBABILITY."
            if detected_anchors else
            "No text anchors → model must rely solely on visual clues. Be conservative, prefer DENY unless visual features are unmistakable."
        ).strip()

        base = (
            f"Role: Industrial Safety Inspector.\n"
            f"Mission: Verify Safety Components. Still searching for: [{current_mission_str}].\n" # 任务聚焦
            
            f"DATA SUMMARY:\n"
            f"DETECTED VISUAL OBJECTS: {detected_objs if detected_objs else 'None'}\n"
            f"VISION TOKENS (OCR/VPR): {tokens_summary}\n"
            f"TEXT ANCHOR MATCH: {anchor_hint}\n"
            f"PRIORITY RULES: {text_weight_rule}\n\n"

            f"**INSTRUCTION (Sequential)**:\n"
            f"1. Search for the following missing items: {targets_to_check_str}.\n" # 检查目标，包含线索
            f"2. For EACH item, answer with a strict tag: **[CONFIRM: ItemName]** if clearly visible, matches the clue, **AND** is supported by Priority Rules. Use **[DENY: ItemName]** otherwise. Use the exact ItemName.\n"
            # 🌟 关键修正：加入 VLM 自检规则
            f"   **CRITICAL RULE**: IF you output [CONFIRM], your SUMMARY MUST NOT contain any negation (e.g., 'not found', 'not visible').\n" 
            f"3. Summarize the scene, describe the location of ANY **[CONFIRM]** item found, and extract any text on the item.\n"
            
            f"\n**OUTPUT FORMAT (Strict)**:\n"
            f"<Confirmation Tags (e.g., [CONFIRM: Item] [DENY: Item])>\n"
            f"SUMMARY: <Your summary. MUST note if the confirmation was based on a text anchor.>\n" # 强调摘要必须提到锚点
            f"STATUS: <FOUND | NOT_FOUND>\n" 
            f"BOX: 0,0,0,0\n"
            f"TEXT: <Detected text on the component, or 'None'>\n"
            f"ACTION: <scan | stop_and_snapshot | complete_report>"
        )
        return base
    def _parse_model_response(self, text: str) -> Tuple[str, Optional[Tuple[float, float, float, float]], str, str]:
        # 🌟 注意：函数签名已更改，现在返回 4 个值：summary, box, final_action, final_status
        import re
        
        # 1. 初始化默认值
        text = text.strip()
        summary = "No detailed summary."
        box = None
        vlm_action = "scan" # VLM 原始建议动作
        targets_updated = False
        target_found_by_summary = None # 新增变量，用于记录通过摘要容错找到的目标
        
        # 2. 正则提取 VLM 输出的关键字段
        
        # 提取 ACTION
        action_match = re.search(r"ACTION:\s*(scan|stop_and_snapshot|complete_report)", text, re.IGNORECASE)
        if action_match:
            vlm_action = action_match.group(1).strip().lower()

        # 提取 TEXT
        text_match = re.search(r"TEXT:\s*(.*)", text, re.IGNORECASE)
        detected_text = text_match.group(1).strip() if text_match else "None"
            
        # 提取 SUMMARY (优化版：匹配 "SUMMARY:" 后的所有内容，直到下一个关键字或字符串结束)
        summary_match = re.search(r"SUMMARY:\s*(.*?)(?=\n(?:STATUS|BOX|TEXT|ACTION):|$)", text, re.DOTALL | re.IGNORECASE)
        if summary_match:
            summary = summary_match.group(1).strip()

        # 3. 检查确认 Tags 并更新任务状态 (targets_updated)
        denial_patterns = [
            r"\bno\b", "not visible", "not found", "not detected", 
            "nothing", "none", "absent", "missing", "没有找到", "未发现"
        ]

        for target_name in self.target_components.keys():
            if re.search(rf"\[CONFIRM:\s*{re.escape(target_name)}\s*\]", text, re.IGNORECASE):
                
                # 🌟 关键修正：否决检查 (Veto Check) 🌟
                is_negated_in_summary = False
                for pattern in denial_patterns:
                    # 使用 summary_match 中提取的 summary 进行检查
                    if re.search(pattern, summary, re.IGNORECASE): 
                        is_negated_in_summary = True
                        break
                        
                if is_negated_in_summary:
                    # 找到 CONFIRM 标签，但摘要包含否定词，因此否决。
                    print(f"[Agent Veto] ❌ VLM outputted [CONFIRM: {target_name}], but Summary is negated. Vetoing confirmation.")
                    continue # 跳过本次确认，不设置 targets_updated = True
                # 🌟 修正结束 🌟
                
                # [核心逻辑] 仅在目标尚未确认时才更新状态
                if not self.target_components[target_name]:
                    print(f"[Agent Confirmation] ✅ VLM Confirmed by TAG: {target_name}. Updating targets.")
                    self.target_components[target_name] = True
                    targets_updated = True
        
        if not targets_updated:
            # Define strong denial phrases (including simple "no " at start or middle)
            # using regex for "no" to avoid matching inside words like "piano"
            denial_patterns = [
                r"\bno\b", "not visible", "not found", "not detected", 
                "nothing", "none", "absent", "missing", "没有找到", "未发现"
            ]
            
            for target_name in self.target_components.keys():
                # Skip if already found
                if self.target_components[target_name]:
                    continue

                # CRITICAL FIX: If VLM explicitly output [DENY: Target], DO NOT run fallback
                if re.search(rf"\[DENY:\s*{re.escape(target_name)}\s*\]", text, re.IGNORECASE):
                    continue

                # Check if target name is in summary
                if target_name.lower() in summary.lower():
                    # Check for negations using regex for robustness
                    is_negated = False
                    for pattern in denial_patterns:
                        if re.search(pattern, summary, re.IGNORECASE):
                            is_negated = True
                            break
                    
                    if not is_negated:
                        # Only confirm if mentioned AND NOT negated
                        print(f"[Agent Confirmation] ⚠️ VLM Confirmed by SUMMARY (Fallback): {target_name}. Updating targets.")
                        self.target_components[target_name] = True
                        targets_updated = True
                        target_found_by_summary = target_name 
                        break
                    
        # 4. 检查任务是否完成
        if not self.all_targets_found and all(self.target_components.values()):
            self.all_targets_found = True
            vlm_action = "complete_report"

        # 5. [核心递减逻辑] 如果 VLM 确认了新目标，调用 AKS 更新
        if targets_updated and self.aks_scorer:
            new_aks_targets = self._get_current_aks_targets()
            print(f"[AKS Dynamic] 🔄 Updating Targets to: '{new_aks_targets}'")
            self.aks_scorer.update_prompt(new_aks_targets)

        # 6. 确定最终 Agent Action 和 Status
        final_action = "scan"
        final_status = "AKS_TRIGGER" 
        
        # 确定 Agent 内部是否有未找到的目标
        targets_remaining = [name for name, found in self.target_components.items() if not found]
        has_missing_targets = bool(targets_remaining) # True if list is not empty
        
        if targets_updated:
            # 发现了新目标，必须拍照
            final_action = "stop_and_snapshot"
            final_status = "TARGET FOUND" 
            
            if target_found_by_summary:
                print(f"[Debug] Found by fallback logic")
                
        # 🌟 关键修正：强制 Agent 覆盖 VLM 的 Action
        elif not has_missing_targets:
            # 所有目标已找到，Agent 确定完成任务
            final_action = "report" 
            final_status = "MISSION_COMPLETE" 
            
        else: 
            # 仍有目标缺失 (has_missing_targets == True)
            
            # 如果 VLM 提议 'complete_report' 或 'stop_and_snapshot'，但 Agent 知道任务未完成，则强制 'scan'
            if vlm_action in ["complete_report", "report", "stop_and_snapshot"]:
                # 任务未完成，ACTION 必须是 scan，除非 targets_updated = True
                final_action = "scan"
                print(f"[Debug] VLM suggested {vlm_action}, but Agent forced scan due to missing targets.")
            else:
                final_action = vlm_action # 默认是 scan
            
            # 检查 DENY 标签 (保持不变)
            all_remaining_denied = False
            if targets_remaining:
                all_remaining_denied = all(re.search(rf"\[DENY:\s*{re.escape(name)}\s*\]", text, re.IGNORECASE) for name in targets_remaining)
            
            if all_remaining_denied:
                final_status = "TARGET_DENIED"

        # BOX 字段解析
        box_match = re.search(r"BOX:\s*([\d.,\s]*)", text, re.IGNORECASE)
        if box_match:
            box = self._parse_box(box_match.group(1).strip())

        return summary, box, final_action, final_status
        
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
        agent_status: str, # 🌟 关键修改：新增 agent_status 参数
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
            agent_status=agent_status, # 🌟 关键修改：存储 agent_status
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
            "not visible",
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


    # class RealtimeAgent: ...

    def _check_and_alert(self, entry: WorkingMemoryEntry) -> None:
        """
        [最终简化] 基于 _parse_model_response 确定的 agent_status 来触发实时告警。
        现在响应 "TARGET FOUND" 状态。
        """
        from datetime import datetime
        
        # 1. 检查 Agent 最终状态 (使用 entry.agent_status 作为主要判断依据)
        # 🌟 修正点：将 TARGET_CONFIRMED 替换为 TARGET FOUND
        is_confirmed = entry.agent_status == "TARGET FOUND" 
        is_complete = entry.agent_status == "MISSION_COMPLETE"
        
        # 2. 确保 metadata["status"] 使用 agent_status
        entry.metadata["status"] = entry.agent_status 
        
        if is_confirmed or is_complete:
            
            # --- 实时控制台告警 ---
            trigger_source = []
            if is_confirmed:
                trigger_source.append("[VLM确认新目标]")
                # 尝试从 summary 中提取目标名称，让告警更具体
                target_name = entry.summary.split(',')[0] if entry.summary else "Target"
            elif is_complete:
                trigger_source.append("[任务完成: 全部目标找到]")
                target_name = "全部关键安全组件"
                
            detected_text = entry.metadata.get("detected_text", "None")
            
            print("\n" + "="*60)
            print("!!! 🚨 TARGET ALERT 目标发现 !!!")
            print(f"时间: {datetime.now().strftime('%H:%M:%S')}")
            print(f"触发源: {' AND '.join(trigger_source)}")
            print(f"**内容摘要**: {entry.summary}") 
            print(f"建议动作: {entry.robot_action}")
            print("="*60 + "\n")
            
        else:
            # 如果不是 CONFIRMED/COMPLETE，但 AKS 触发了，我们仍将其标记为 CHECKING 或 AKS_TRIGGER
            entry.metadata["status"] = entry.agent_status