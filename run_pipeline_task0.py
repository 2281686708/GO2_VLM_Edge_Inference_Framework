"""Entry point wiring perception, realtime agent, and report generation."""
from __future__ import annotations

import argparse
from pathlib import Path

# 确保 Service 导入正确
from agent.mllm_service.service import QwenVLService
from agent.realtime_agent_task0 import RealtimeAgent
from agent.tools.target_matcher_task0 import TargetMatcher
from memory.memory_service_task0 import MemoryService

# 导入两个版本的 perception 函数
from perception.video_frontend_task0 import stream_events_rt
# 假设旧的非实时函数在这个文件 (如果你的旧文件叫 video.py，请修改这里)
# try:
#     from perception.video_stream import stream_events
# except ImportError:
#     # 如果找不到旧文件，定义一个 dummy 函数防止报错（只要你跑 realtime 模式就没事）
#     def stream_events(*args, **kwargs):
#         raise NotImplementedError("Old stream_events not found.")

from ui_report.report_agent_task0 import ReportAgent


def run_demo(
    video_source: str,
    output_dir: str,
    max_events: int = -1,
    target_text: str | None = None,
    target_image: str | None = None,
    realtime: bool = False,
    camera: bool = False,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    
    # 1. 清理记忆
    memory_store = output / "memory" / "working_memory.json"
    if memory_store.exists():
        memory_store.unlink()
    
    memory = MemoryService(memory_store)
    
    # 2. 初始化 Qwen 模型
    print(">>> Initializing Intelligence Core (Qwen2.5-VL)...")
    model = QwenVLService(
        model_repo=str(Path("~/jpy/Qwen_quan/Qwen2.5-VL-3B-Instruct-AWQ-Int4").expanduser()),
        download_with_modelscope=False,
    )
    
    # --- [新增] 智能 Prompt 扩展步骤 ---
    final_prompt = target_text
    if target_text and len(target_text.split()) < 10: # 如果输入很短，且不是具体描述
        print(f"\n[Thinking] Translating abstract intent: '{target_text}'...")
        try:
            # 让 LLM 把 "check safety" 变成 "fire, smoke, falling person..."
            expanded = model.expand_prompt(target_text)
            print(f"[Thinking] Expanded Concept: '{expanded}'")
            # 组合策略：保留原始词 + 扩展词，增加鲁棒性
            final_prompt = f"{target_text}, {expanded}"
        except Exception as e:
            print(f"[Warning] Prompt expansion failed: {e}. Using original.")
            final_prompt = target_text
    # ----------------------------------

    matcher = TargetMatcher(Path(target_image)) if target_image else None
    
    # 3. 初始化 Agent
    agent = RealtimeAgent(memory, model, target_text=target_text, target_matcher=matcher)

    # 4. 启动感知流 (传入 final_prompt)
    if realtime:
        print(f"\n>>> Starting Patrol Mode. Target: [{final_prompt}]")
        is_camera = camera or str(video_source).isdigit() or "/dev/video" in str(video_source)
        
        # [修改] 传入一个很大的数 (如 99) 给 stream_events_rt，
        # 从而避免它内部的硬性事件限制，直到视频播完。
        # 如果你的 stream_events_rt 接受 None 或 -1，可以直接传入。
        events = stream_events_rt(
            video_source, 
            output_dir, 
            max_events=max_events if max_events > 0 else 99, 
            camera=is_camera,
            target_text=final_prompt
        )
    else:
        events = stream_events(video_source, output_dir, max_events=99)

    # 5. 处理事件主循环 - 🌟 结构修正从这里开始 🌟
    try:
        for event in events:
            agent.submit_event(event)
            # [实时反馈]
            print(f"[Pipeline] Event {event.clip_id} submitted. Timestamp: {event.start_time}")
            # 💡 这里不再检查 max_events，让循环自然运行直到 events 迭代器为空（即视频结束）

    except KeyboardInterrupt:
        print("\n[Pipeline] Patrol stopped by user (KeyboardInterrupt).")
    except Exception as e:
        # 捕捉其他异常，确保程序不会崩溃
        print(f"\n[Pipeline] An unexpected error occurred during processing: {e}")
    finally:
        # [关键] 无论循环如何结束，都执行收尾工作
        print("\n[Pipeline] Finalizing mission...")
        
        # 确保 Agent 完成所有排队任务
        agent.wait_until_idle()
        agent.close()
        
        # 6. 生成报告
        report_path = output / "mission_report_final.md"
        print(f"[Pipeline] Generating comprehensive report at {report_path}...")
            
        # 使用 ReportAgent 生成包含 narrative 和 timeline 的报告
        report_agent = ReportAgent(memory, model)
        report_agent.generate_summary(report_path)
            
        return report_path



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full GO2 pipeline demo")
    parser.add_argument("--source", help="Video file path or camera index/GStreamer string")
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Use live camera stream instead of a video file",
    )
    parser.add_argument(
        "--camera-device",
        default="/dev/video0",
        help="V4L2 device path for camera",
    )
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--max-events", type=int, default=1)
    parser.add_argument("--target-text", help="Description of the object of interest")
    parser.add_argument("--target-image", help="Reference image for similarity matching")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Enable realtime producer-consumer mode"
    )
    
    args = parser.parse_args()
    
    video_source = args.source
    if args.camera:
        # GStreamer string example (optional, can just use '0')
        video_source = args.camera_device 
        
    if video_source is None and not args.camera:
        # Default fallback for testing
        print("Warning: No source provided, defaulting to '0' (Webcam)")
        video_source = "0"

    report = run_demo(
        video_source,
        args.output,
        args.max_events,
        target_text=args.target_text,
        target_image=args.target_image,
        realtime=args.realtime,
        camera=args.camera, 
    )
    print(f"Report written to {report}")