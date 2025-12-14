"""Offline report generator using stored memories."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TYPE_CHECKING

from memory.memory_service_task0 import MemoryService
from memory.schemas_task1 import WorkingMemoryEntry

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

    def generate_summary(self, output_path: Path) -> Path:
        """
        生成结构化的任务报告。
        该方法依赖于 RealtimeAgent 已经将最终状态 ("TARGET FOUND" / "CHECKING") 
        写入 WorkingMemoryEntry.metadata["status"]。
        """
        from datetime import datetime
        
        # 1. 获取所有事件，按时间排序
        all_entries = sorted(self.memory.working_memory, key=lambda e: e.created_at)
        
        if not all_entries:
            print("No memory entries found to generate report.")
            # 返回一个空的报告路径或引发错误，取决于您的标准
            output_path.write_text("# GO2 Mission Report\n\nNo events recorded.", encoding="utf-8")
            return output_path
        
        # 2. 🌟 过滤逻辑：只读取 VLM Worker 已经存储的最终状态 🌟
        # matched_entries 用于 Narrative 和 Key Target Highlight 部分
        matched_entries = []
        for e in all_entries:
            # 直接读取 VLM Worker 已经判断并存储在 metadata 中的最终状态
            final_status = e.metadata.get("status")
            
            # 只有状态为 "TARGET FOUND" 的事件才被认为是“已发现”的关键事件
            if final_status == "TARGET FOUND":
                matched_entries.append(e)

        # --- 3. 构建报告内容 ---
        lines: List[str] = [
            "# GO2 Mission Report (Comprehensive)",
            f"Generated at {datetime.utcnow().isoformat()}",
            "",
        ]
        
        # 3.1. 叙事概览 (Narrative Overview)
        if matched_entries:
            narrative = self._build_narrative(matched_entries)
            lines.append("## Narrative Overview (Key Findings)")
        else:
            # 如果双重过滤后没有事件，则使用所有事件生成“未发现”报告
            narrative = self._build_narrative(all_entries)
            lines.append("## Narrative Overview (Patrol Log - No Key Match Found)")
            
        if narrative:
            lines.append(narrative)
            lines.append("")
        
        # 3.2. 完整事件时间线 (Full Event Timeline)
        lines.append("## Full Event Timeline")
        # 传入所有事件和 VLM 确认的事件 (matched_entries)，用于 _render_events_timeline 排版标记
        lines.extend(self._render_events_timeline(all_entries, output_path.parent, matched_entries))
        lines.append("")

        # 3.3. 目标回顾 (Key Target Highlight)
        # 突出显示 VLM 确认命中事件中最新的一个
        target = matched_entries[-1] if matched_entries else None
        
        if target:
            lines.append("## Key Target Highlight")
            # 假设 _render_target_section 存在
            lines.extend(self._render_target_section(target, output_path.parent)) 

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

    def _build_narrative(self, entries: List[WorkingMemoryEntry]) -> Optional[str]:
        """
        根据输入的事件列表生成报告的叙事概览。
        该方法现在依赖于 RealtimeAgent 写入的 'status' 字段。
        """
        from typing import Optional
        
        if not entries:
            return "No events recorded."
            
        # 🌟 关键修正：使用内存中存储的最终状态 ("TARGET FOUND") 🌟
        # 检查传入的列表是否包含任何 VLM 确认的命中事件
        is_finding_report = any(e.metadata.get("status") == "TARGET FOUND" for e in entries)
        
        if is_finding_report:
            instruction = "请根据下列【已确认发现目标】的关键事件，串联成一段简洁的中文总结。重点描述目标的特征、位置和状态。"
            # 优化：只将 TARGET FOUND 的事件摘要传入 VLM 进行总结，减少噪音
            summaries_to_use = [
                e.summary 
                for e in entries 
                if e.metadata.get("status") == "TARGET FOUND"
            ]
            
        else:
            instruction = "请根据下列巡检记录，总结机器人的搜寻过程，并说明在这些区域均未发现目标。"
            # 未发现时，将所有事件摘要传入 VLM 进行总结
            summaries_to_use = [e.summary for e in entries]

        prompt_lines = [instruction]
        
        # 构造 VLM 提示词，仅使用被选中的摘要
        for i, summary in enumerate(summaries_to_use):
            # 找到对应的原始 entry (为了提取 metadata 信息)
            entry = next((e for e in entries if e.summary == summary), None)
            
            meta_desc = f"Action: {entry.robot_action or 'N/A'}" if entry else "Action: N/A"
            
            if entry and "target_similarity" in entry.metadata:
                meta_desc += f", Conf: {entry.metadata['target_similarity']}"
                
            # 这里使用 summary_to_use 中的摘要，而不是原始 entries 中的 e.summary
            prompt_lines.append(
                f"- 事件 {i+1}: {summary.strip()} ({meta_desc})"
            )
                
        prompt = "\n".join(prompt_lines)
        
        if not self.model:
            # 当模型不可用时，回退到纯文本拼接
            return " ".join(line.lstrip("- ") for line in prompt_lines[1:])
        try:
            # 调用 VLM 生成叙事报告
            response = self.model.infer(prompt, [])
        except Exception as exc: 
            print(f"[ReportAgent] narrative generation failed: {exc}")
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