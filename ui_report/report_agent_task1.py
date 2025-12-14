"""Offline report generator using stored memories."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TYPE_CHECKING

from memory.memory_service_task1 import MemoryService
from memory.schemas_task1 import WorkingMemoryEntry
import re  # <-- 🌟 修正：导入正则表达式模块 🌟
    
if TYPE_CHECKING:
    from agent.mllm_service.service import QwenVLService


class ReportAgent:
    def __init__(
        self,
        memory_service: MemoryService,
        model_service: "QwenVLService | None" = None,
        max_analysis_images: int = 2,
    ) -> None:
        self.memory = memory_service
        self.model = model_service
        self.max_analysis_images = max_analysis_images

    def generate_summary(
        self, 
        output_path: Path, 
        final_action: str,          # 新增: "report" 或 "alert"
        mission_status: str,        # 新增: "SUCCESS" 或 "INCOMPLETE"
        missing_targets: str        # 新增: 缺失的目标 (逗号分隔)
    ) -> Path:
        """
        生成结构化的任务报告。根据 final_action 决定是生成最终报告还是缺失警报。
        """
        from datetime import datetime
        
        # 1. 获取所有事件，按时间排序
        all_entries = sorted(self.memory.working_memory, key=lambda e: e.created_at)
        
        if not all_entries:
            print("No memory entries found to generate report.")
            output_path.write_text("# GO2 Mission Report\n\nNo events recorded.", encoding="utf-8")
            return output_path
        
        # 2. 🌟 过滤逻辑保持不变 🌟
        matched_entries = []
        for e in all_entries:
            final_status = e.metadata.get("status")
            if final_status == "TARGET FOUND":
                matched_entries.append(e)

        # --- 3. 构建报告内容：根据 final_action 定制标题和前言 ---
        if final_action == "alert":
            report_title = f"🚨 EMERGENCY ALERT: Mission Incomplete"
            mission_summary = (
                f"**Mission Status**: {mission_status}\n\n"
                f"The patrol was interrupted or concluded without finding all critical safety components.\n"
                f"**MISSING COMPONENTS**: `{missing_targets}`. Immediate manual inspection is required."
            )
        else: # final_action == "report"
            report_title = f"✅ Final Safety Inspection Report"
            mission_summary = (
                f"**Mission Status**: {mission_status}\n\n"
                f"The robot successfully confirmed all critical safety components: Fire Hydrant, Exit Sign, and Fire Alarm Call Point."
            )

        lines: List[str] = [
            f"# {report_title}",
            f"Generated at {datetime.utcnow().isoformat()}",
            "",
            mission_summary, # 加入定制的总结
            "",
        ]
        
        # 3.1. 叙事概览 (Narrative Overview)
        # 调用 _build_narrative，它将根据 matched_entries 状态自行决定是成功叙事还是未发现叙事
        if matched_entries:
            # 如果有发现的事件，传入 matched_entries
            narrative = self._build_narrative(matched_entries, final_action=final_action,missing_targets=missing_targets)
            lines.append("## Key Findings & Narrative Overview")
        else:
            # 如果没有发现，传入所有事件，让 VLM 总结巡逻日志
            narrative = self._build_narrative(all_entries, final_action=final_action,missing_targets=missing_targets)
            lines.append("## Patrol Log Narrative (No Key Match Confirmed)")
            
        if narrative:
            lines.append(narrative)
            lines.append("")
        
        # 3.2. 完整事件时间线 (Full Event Timeline)
        lines.append("## Full Event Timeline")
        lines.extend(self._render_events_timeline(all_entries, output_path.parent, matched_entries))
        lines.append("")

        # 3.3. 目标回顾 (Key Target Highlight)
        # 突出显示 VLM 确认命中事件中最新的一个
        target = matched_entries[-1] if matched_entries else None
        
        if target:
            lines.append("## Key Target Highlight")
            lines.extend(self._render_target_section(target, output_path.parent)) 
        # 🚨 注意：如果任务失败 (alert)，这里不展示 Highlight 也是合理的，可以根据需求保留或移除。

        # 4. 写入文件
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    def _render_target_section(self, entry: WorkingMemoryEntry, base_dir: Path) -> List[str]:
        annotated = self._annotate_keyframe(entry, base_dir)
        block: List[str] = [
            f"- Time: {entry.created_at.isoformat()}",
            f"- Summary: {entry.summary}",
            f"- Robot Action: {entry.robot_action or 'N/A'}",
        ]
        meta_lines = self._format_metadata(entry)
        if meta_lines:
            block.extend(meta_lines)
        analysis = entry.analysis or self._analyze_entry(entry)
        if analysis:
            entry.analysis = analysis
            block.append("")
            block.append("> Detailed Analysis:")
            block.append(f"> {analysis.strip()}")
            self.memory.update_entry_analysis(entry)
        block.append("")
        if annotated:
            rel = self._rel_path(annotated, base_dir)
            block.append(f"![target_event]({rel})")
        block.append("")
        return block

    # 假设 missing_targets 从 ReportAgent.generate_summary 传递过来
    def _build_narrative(self, entries: List[WorkingMemoryEntry], final_action: str, missing_targets: str) -> Optional[str]:
        """
        根据输入的事件列表生成报告的叙事概览。
        """
        if not entries:
            return "No events recorded."
            
        is_finding_report = any(e.metadata.get("status") == "TARGET FOUND" for e in entries)
        
        # --- 1. 提取已找到的目标 (用于报告) ---
        found_targets = []
        if is_finding_report:
            for e in entries:
                if e.metadata.get("status") == "TARGET FOUND":
                    # 从 VLM 原始响应中提取 CONFIRM 标签确认的目标名称
                    raw_response = e.metadata.get("vlm_raw_response", "")
                    confirmed = re.findall(r"\[CONFIRM:\s*(.*?)\s*\]", raw_response, re.IGNORECASE)
                    if confirmed:
                        found_targets.extend(confirmed)
        
        found_targets_str = ", ".join(sorted(list(set(found_targets)))) if found_targets else "无"
        
        # --- 2. 构造指令 ---
        if final_action == "alert":
            
            # 🌟 关键修正 A: 强制结构化信息前置，防止被截断 🌟
            instruction = (
                "Mission Incomplete (任务未完成). "
                "请**立即**以 Markdown 列表形式总结任务状态：\n"
                f"* **已发现目标**: {found_targets_str}\n"
                f"* **缺失目标**: {missing_targets}\n\n"
                "然后，请根据下列巡检记录，精确地总结机器人的搜寻过程和发现的事件。**严禁添加巡检记录中未提及的任何场景或物体。**"
            )
            summaries_to_use = [e.summary for e in entries] 
            
        elif is_finding_report:
            instruction = (
                "Mission SUCCESS (任务成功). 请根据下列【已确认发现目标】的关键事件，"
                f"串联成一段简洁的中文总结。已确认目标: {found_targets_str}。"
                "重点描述目标的特征、位置和状态。**严禁添加巡检记录中未提及的任何场景或物体。**"
            )
            summaries_to_use = [
                e.summary 
                for e in entries 
                if e.metadata.get("status") == "TARGET FOUND"
            ]
            
        else:
            instruction = "Patrol Log. 请根据下列巡检记录，总结机器人的搜寻过程，并说明在这些区域均未发现目标。"
            summaries_to_use = [e.summary for e in entries]

        prompt_lines = [instruction]
        
        # 构造 VLM 提示词，仅使用被选中的摘要
        for i, summary in enumerate(summaries_to_use):
            entry = next((e for e in entries if e.summary == summary), None)
            
            meta_desc = f"Action: {entry.robot_action or 'N/A'}" if entry else "Action: N/A"
            
            if entry and "target_similarity" in entry.metadata:
                meta_desc += f", Conf: {entry.metadata['target_similarity']}"
                
            prompt_lines.append(
                f"- 事件 {i+1}: {summary.strip()} ({meta_desc})"
            )
                
        prompt = "\n".join(prompt_lines)
        
        if not self.model:
            # 当模型不可用时，回退到纯文本拼接
            return "\n".join(f"**事件 {i+1}**: {summary.strip()}" for i, summary in enumerate(summaries_to_use))
            
        try:
            # 🌟 关键修正 B: 增加 VLM 的最大输出长度 🌟
            # 假设 self.model.infer 接受 max_new_tokens 参数
            response = self.model.infer(prompt, []) # 尝试更大的输出长度
        except Exception as exc: 
            print(f"[ReportAgent] narrative generation failed: {exc}")
            # 在 VLM 失败时，返回结构化信息和摘要，保证关键信息不丢失
            if final_action == "alert":
                return f"任务状态总结:\n* 已发现目标: {found_targets_str}\n* 缺失目标: {missing_targets}\n\nVLM 叙事生成失败。以下是原始摘要：\n" + "\n".join(f"- {s}" for s in summaries_to_use)
            return "Generation failed."
            
        return response.get("answer", "").strip()

    def _analyze_entry(self, entry: WorkingMemoryEntry) -> Optional[str]:
        if not self.model:
            return None
        images = [Path(p) for p in entry.evidence_paths if Path(p).exists()]
        if not images:
            return None
        if entry.metadata.get("target_status") == "missed":
            return None
        prompt = (
            "你是一名任务复盘分析师。请用连续的段落描述画面：先说明目标出现前的具体场景，再描述目标出现时的关键细节。"
            "不要使用标题或列表，保持自然语气。"
            f"\n事件摘要：{entry.summary}"
        )
        try:
            response = self.model.infer(prompt, images[: self.max_analysis_images])
        except Exception as exc:  # pragma: no cover - defensive against inference failures
            print(f"[ReportAgent] analysis failed for {entry.event_ref}: {exc}")
            return None
        return response.get("answer")

    def _annotate_keyframe(self, entry: WorkingMemoryEntry, base_dir: Path) -> Optional[Path]:
        import cv2

        if not entry.evidence_paths:
            return None
        keyframe = Path(entry.evidence_paths[0])
        if not keyframe.exists():
            return None
        frame = cv2.imread(str(keyframe))
        if frame is None:
            return None
        height, width = frame.shape[:2]
        box_str = entry.metadata.get("qwen_box")
        if box_str:
            coords = [float(c) for c in box_str.split(",")[:4]]
            x1 = int(coords[0] * width)
            y1 = int(coords[1] * height)
            x2 = int(coords[2] * width)
            y2 = int(coords[3] * height)
        else:
            template_path = entry.metadata.get("target_image")
            if not template_path:
                return None
            template_file = Path(template_path)
            if not template_file.exists():
                return None
            template = cv2.imread(str(template_file))
            if template is None:
                return None
            result = cv2.matchTemplate(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
                cv2.TM_CCOEFF_NORMED,
            )
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            th, tw = template.shape[:2]
            x1, y1 = max_loc
            x2, y2 = x1 + tw, y1 + th
            entry.metadata["template_score"] = f"{max_val:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = entry.metadata.get("target_description") or "target"
        label = label.encode("ascii", errors="ignore").decode() or "target"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        annotated_dir = base_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        annotated_path = annotated_dir / f"{entry.event_ref}_annotated.jpg"
        cv2.imwrite(str(annotated_path), frame)
        return annotated_path

    def _format_metadata(self, entry: WorkingMemoryEntry) -> List[str]:
        display = self._public_metadata(entry)
        if not display:
            return []
        lines = ["- Metadata:"]
        for key, value in display.items():
            lines.append(f"  - {key}: {value}")
        return lines

    def _public_metadata(self, entry: WorkingMemoryEntry) -> Dict[str, str]:
        return {
            key: value
            for key, value in entry.metadata.items()
            if not key.startswith("target_")
        }

    def _select_target_entry(self, entries: List[WorkingMemoryEntry]) -> Optional[WorkingMemoryEntry]:
        targets = [
            entry
            for entry in entries
            if entry.metadata.get("target_status") == "matched"
        ]
        if targets:
            return targets[-1]
        return entries[-1] if entries else None

    def _rel_path(self, path: Path, base: Path) -> str:
        try:
            return str(path.resolve().relative_to(base.resolve()))
        except Exception:
            return str(path)
        

    def _render_events_timeline(
        self, 
        entries: List[WorkingMemoryEntry], 
        base_dir: Path, # <--- 我们已经传入了这个参数，直接用它！
        matched_entries: List[WorkingMemoryEntry]
    ) -> List[str]:
        lines = []
        confirmed_ids = {e.event_ref for e in matched_entries}

        for i, entry in enumerate(entries):
            timestamp_str = entry.created_at.strftime("%H:%M:%S")
            is_matched = entry.event_ref in confirmed_ids
            
            icon = "✅ [TARGET FOUND]" if is_matched else "👀 [Checking]"
            prefix = "" if is_matched else "> "
            
            lines.append(f"### Event {i+1}: {timestamp_str} {icon}")
            lines.append(f"{prefix}**Summary**: {entry.summary}")
            lines.append(f"{prefix}**Action**: {entry.robot_action or 'N/A'}")
            
            # 展示图片
            if entry.evidence_paths:
                # 假设 evidence_paths 存储的是相对文件名 (e.g., "aks_123.jpg")
                # 或者是 "Compressed Token 1" 这种占位符
                
                # 【修改点开始】-------------------------------------------------
                # 1. 获取证据文件名
                evidence_name = entry.evidence_paths[0]
                
                # 2. 尝试构建完整路径
                # 注意：Compressed Token 是虚拟名字，如果存储的是这个，我们需要找到真实文件
                # 通常真实文件在 base_dir/compressed/ 下，或者就是 base_dir/ 下
                
                # 尝试 A: 直接在 base_dir 下找 (如果是相对路径)
                potential_path_a = base_dir / evidence_name
                
                # 尝试 B: 在 compressed 子目录下找 (通常 TokenCompressor 输出在这里)
                # 假设 evidence_name 是 "aks_123.jpg" 这样的文件名
                # 如果 evidence_name 是 "Compressed Token 1"，我们可能找不到图片，需要容错
                potential_path_b = base_dir / "compressed" / f"{entry.event_ref}.jpg"
                
                final_img_path = None
                
                if potential_path_a.exists():
                    final_img_path = potential_path_a
                elif potential_path_b.exists():
                    final_img_path = potential_path_b
                
                if final_img_path:
                    # 计算相对于报告文件的相对路径，以便在 Markdown 中正确显示
                    rel_path = self._rel_path(final_img_path, base_dir)
                    width = "400" if is_matched else "200"
                    lines.append(f"{prefix}<img src='{rel_path}' width='{width}'>")
                # 【修改点结束】-------------------------------------------------
            
            lines.append("---")
        return lines