"""Entry point wiring perception, realtime agent, and report generation."""
from __future__ import annotations

import argparse
from pathlib import Path

# 确保 Service 导入正确
from agent.mllm_service.service import QwenVLService
from agent.realtime_agent_task1 import RealtimeAgent
from agent.tools.target_matcher_task1 import TargetMatcher
from memory.memory_service_task1 import MemoryService
from video_processor.aks_scorer_task1 import AKSScorer  # [新增] 导入 AKSScorer

# 导入两个版本的 perception 函数
try:
    from perception.video_frontend_task1 import stream_events_rt 
except ImportError:
    # 如果找不到，提供一个假的实现或者报错
    def stream_events_rt(*args, **kwargs):
        raise NotImplementedError("perception.video_frontend_task1 not found.")

# # 假设旧的非实时函数在这个文件
# try:
#     from perception.video_stream import stream_events
# except ImportError:
#     def stream_events(*args, **kwargs):
#         raise NotImplementedError("Old stream_events not found.")

from ui_report.report_agent_task1 import ReportAgent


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
    
    # 3. 初始化 AKS Scorer (共享实例)
    # 这里的 target_text 将被视为初始的任务名称，例如 "Safety Inspection"
    # 我们先给它一个包含所有目标的初始 prompt，或者让 Agent 稍后通过 update_prompt 覆盖它
    # 建议：直接初始化为包含所有目标的列表，或者一个通用的 "safety hazards"
    print(f"\n[Init] Initializing Shared AKS Scorer...")
    
    # 为了兼容方案 2，我们初始化一个包含所有目标的 Prompt
    initial_aks_prompt = "Fire Hydrant, Exit Sign, Fire Alarm Call Point" 
    # 如果用户通过命令行传入了特定的 target_text，且不是 "Check Floor Safety Components" 这种任务名
    # 我们可以选择用用户的输入。但在本方案中，target_text 更多是任务描述。
    
    # 创建共享实例
    aks_scorer = AKSScorer(prompt=initial_aks_prompt)
    
    # 4. 初始化 Agent
    # 将共享的 aks_scorer 传递给 Agent
    matcher = TargetMatcher(Path(target_image)) if target_image else None
    agent = RealtimeAgent(
        memory_service=memory, 
        model_service=model, 
        target_text=target_text, # 这里的 target_text 是任务名称 (如 "Check Floor Safety")
        target_matcher=matcher,
        aks_scorer=aks_scorer    # [关键] 传入共享的 AKS 实例
    )

    # 5. 启动感知流 (传入共享的 aks_scorer)
    if realtime:
        print(f"\n>>> Starting Patrol Mode. Video Source: {video_source}")
        is_camera = camera or str(video_source).isdigit() or "/dev/video" in str(video_source)
        
        # [修改] 传入共享的 aks_scorer
        events = stream_events_rt(
            source=video_source, 
            output_dir=output_dir, 
            max_events=max_events if max_events > 0 else 99, 
            camera=is_camera,
            target_text=None, # 设为 None，强制 stream_events_rt 使用传入的 aks_scorer
            aks_scorer=aks_scorer # [关键] 传入共享实例
        )
    else:
        # 非实时模式暂不修改，保持原样或根据需要调整
        events = stream_events(video_source, output_dir, max_events=99)

    # 6. 处理事件主循环
    try:
        for event in events:
            agent.submit_event(event)
            # [实时反馈]
            print(f"[Pipeline] Event {event.clip_id} submitted. Timestamp: {event.start_time}")
            # 💡 循环自然运行直到 events 迭代器为空

    except KeyboardInterrupt:
        print("\n[Pipeline] Patrol stopped by user (KeyboardInterrupt).")
    except Exception as e:
        # 捕捉其他异常，确保程序不会崩溃
        print(f"\n[Pipeline] An unexpected error occurred during processing: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # [关键] 无论循环如何结束，都执行收尾工作
        print("\n[Pipeline] Finalizing mission...")
        
        # 确保 Agent 完成所有排队任务
        agent.wait_until_idle()
        agent.close()
        
        # 检查任务完成状态
        missing_targets = agent._get_current_aks_targets() # 获取剩余未找目标
        
        if agent.all_targets_found:
            final_status = "SUCCESS"
            final_action = "report" # 最终动作：生成报告
            print("[Pipeline] ✅ Mission Complete: All safety components confirmed.")
        else:
            final_status = "INCOMPLETE"
            final_action = "alert" # 最终动作：生成警报
            print(f"[Pipeline] ⚠️ Mission Incomplete. Missing targets: [{missing_targets}].")
        
        # 7. 生成报告
        report_path = output / "mission_report_final.md"
        print(f"[Pipeline] Generating comprehensive report at {report_path}...")
            
        # [核心修改] 使用 ReportAgent 生成包含 narrative 和 timeline 的报告
        report_agent = ReportAgent(memory, model)
        
        # 确保 ReportAgent.generate_summary 已经修改为接受这些参数
        # 请确保您已在 ui_report/report_agent.py 中完成了相应的修改。
        # 调用 generate_summary 时，传入所有必要的状态信息：
        report_agent.generate_summary(
            report_path, 
            final_action=final_action,   # 传入 "report" 或 "alert"
            mission_status=final_status, # 传入 "SUCCESS" 或 "INCOMPLETE"
            missing_targets=missing_targets # 传入缺失的目标列表
        )
            
        return report_path # 保持原有的返回路径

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
    parser.add_argument("--target-text", help="Task Description (e.g. 'Check Floor Safety')")
    parser.add_argument("--target-image", help="Reference image for similarity matching")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Enable realtime producer-consumer mode"
    )
    
    args = parser.parse_args()
    
    video_source = args.source
    if args.camera:
        video_source = args.camera_device 
        
    if video_source is None and not args.camera:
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