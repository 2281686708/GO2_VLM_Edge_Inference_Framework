"""
Unified Entry point for GO2 VLM Pipeline.
支持动态切换旧任务 (Task 0 - 单目标搜索) 和新任务 (Task 1 - 安全组件检查) 的完整逻辑。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# --- 1. 公共基础服务导入 ---
from agent.mllm_service.service import QwenVLService

# ✅ 修正导入：将 MemoryService 的两个版本导入并使用别名，以便在主程序中初始化
from memory.memory_service_task0 import MemoryService as MemoryService_Task0
from memory.memory_service_task1 import MemoryService as MemoryService_Task1
# 注意：如果 Task 0/1 的报告Agent中也使用了 MemoryService，
# 那么它们必须在各自的函数内部或在 report_agent 内部被正确导入并使用。


# ==========================================
# 任务 0 执行逻辑 (旧代码 _task0 版本)
# ==========================================
def run_task_0(
    video_source, output_dir, max_events, target_text, target_image, 
    realtime, camera, model, memory_instance # 接收已实例化的 memory 对象
):
    print("\n>>> [系统] 正在加载任务 0 (Old Logic - Task 0 Versions)...")
    
    # -----------------------------------------------------------
    # [核心修改] 动态导入 _task0 后缀的旧模块
    # -----------------------------------------------------------
    from perception.video_frontend_task0 import stream_events_rt
    from agent.realtime_agent_task0 import RealtimeAgent
    from agent.tools.target_matcher_task0 import TargetMatcher 
    from video_processor.aks_scorer_task0 import AKSScorer 
    from ui_report.report_agent_task0 import ReportAgent # 报告Agent也需要导入
    # -----------------------------------------------------------

    print(">>> [Task 0] 单目标搜索模式 (Single Object Search)")

    # 1. 处理 Prompt (旧逻辑：支持 LLM 扩展)
    final_prompt = target_text
    # 如果没有提供 target_text，询问用户
    if not final_prompt:
        print("\n[交互] 您选择了旧任务，但未提供目标描述。")
        final_prompt = input("请输入目标描述 (例如 'find fire extinguisher'): ").strip()
    
    # 简单的 Prompt 扩展逻辑
    if final_prompt and len(final_prompt.split()) < 10:
        print(f"\n[Thinking] Translating abstract intent: '{final_prompt}'...")
        try:
            expanded = model.expand_prompt(final_prompt)
            print(f"[Thinking] Expanded Concept: '{expanded}'")
            final_prompt = f"{final_prompt}, {expanded}"
        except Exception as e:
            print(f"[Warning] Prompt expansion failed: {e}. Using original.")

    # 2. 初始化 Agent (旧版签名)
    matcher = TargetMatcher(Path(target_image)) if target_image else None
    
    try:
        # 将已实例化的 memory_instance 传递给 Agent
        agent = RealtimeAgent(memory_instance, model, target_text=final_prompt, target_matcher=matcher)
    except TypeError:
        # 兼容旧版 Agent 可能需要的 aks_scorer 参数
        agent = RealtimeAgent(memory_instance, model, target_text=final_prompt, target_matcher=matcher, aks_scorer=None)

    # 3. 启动流
    if realtime:
        print(f"\n>>> Starting Patrol Mode (Task 0). Target: [{final_prompt}]")
        is_camera = camera or str(video_source).isdigit() or "/dev/video" in str(video_source)
        
        events = stream_events_rt(
            source=video_source, 
            output_dir=output_dir, 
            max_events=max_events if max_events > 0 else 99, 
            camera=is_camera,
            target_text=final_prompt          
        )
    else:
        print("Task 0 非实时模式未完全适配，尝试使用实时流逻辑...")
        events = stream_events_rt(video_source, output_dir, max_events=99, target_text=final_prompt)

    # 4. 进入通用执行循环
    return _execute_loop(agent, events, output_dir, model, memory_instance, task_type="0")


# ==========================================
# 任务 1 执行逻辑 (新代码 - _task1 版本)
# ==========================================
def run_task_1(
    video_source, output_dir, max_events, target_text, target_image, 
    realtime, camera, model, memory_instance # 接收已实例化的 memory 对象
):
    print("\n>>> [系统] 正在加载任务 1 (New Logic - Task 1 Versions)...")

    # -----------------------------------------------------------
    # [核心修改] 动态导入 _task1 后缀的模块
    # -----------------------------------------------------------
    from perception.video_frontend_task1 import stream_events_rt
    from agent.realtime_agent_task1 import RealtimeAgent
    from agent.tools.target_matcher_task1 import TargetMatcher
    from video_processor.aks_scorer_task1 import AKSScorer 
    from ui_report.report_agent_task1 import ReportAgent
    # -----------------------------------------------------------

    print(">>> [Task 1] 安全组件检查模式 (Safety Component Check)")

    # 1. 初始化共享 AKS Scorer
    initial_aks_prompt = "Fire Hydrant Cabinet, Exit Sign"
    print(f"\n[Init] Initializing Shared AKS Scorer with prompt: '{initial_aks_prompt}'...")
    aks_scorer = AKSScorer(prompt=initial_aks_prompt)

    # 2. 初始化 Agent (新版签名，传入 aks_scorer)
    matcher = TargetMatcher(Path(target_image)) if target_image else None
    task_name = target_text if target_text else "Safety Inspection"
    
    agent = RealtimeAgent(
        memory_service=memory_instance, 
        model_service=model, 
        target_text=task_name, 
        target_matcher=matcher,
        aks_scorer=aks_scorer # [关键] 传入共享实例
    )

    # 3. 启动流
    if realtime:
        print(f"\n>>> Starting Patrol Mode (Task 1). Video Source: {video_source}")
        is_camera = camera or str(video_source).isdigit() or "/dev/video" in str(video_source)
        
        events = stream_events_rt(
            source=video_source, 
            output_dir=output_dir, 
            max_events=max_events if max_events > 0 else 99, 
            camera=is_camera,
            target_text=None,     
            aks_scorer=aks_scorer 
        )
    else:
        events = stream_events_rt(video_source, output_dir, max_events=99, target_text=None, aks_scorer=aks_scorer)
    
    # 4. 进入通用执行循环
    return _execute_loop(agent, events, output_dir, model, memory_instance, task_type="1")


# ==========================================
# 通用事件处理循环 (Shared Loop)
# ==========================================
def _execute_loop(agent, events, output_dir, model, memory, task_type):
    output = Path(output_dir)
    try:
        for event in events:
            agent.submit_event(event)
            print(f"[Pipeline] Event {event.clip_id} submitted. Timestamp: {event.start_time}")
            
    except KeyboardInterrupt:
        print("\n[Pipeline] Patrol stopped by user.")
    except Exception as e:
        print(f"\n[Pipeline] Error: {e}")
        traceback.print_exc()
    finally:
        print("\n[Pipeline] Finalizing mission...")
        
        # 确保 Agent 完成所有处理
        if hasattr(agent, 'wait_until_idle'):
            agent.wait_until_idle()
        if hasattr(agent, 'close'):
            agent.close()
        
        # --- 报告生成逻辑 (区分新旧) ---
        report_path = output / "mission_report_final.md"
        print(f"[Pipeline] Generating report at {report_path}...")
        
        # [动态导入 ReportAgent]
        if task_type == "0":
            print("[Report] Using Legacy Report Agent (_task0)...")
            from ui_report.report_agent_task0 import ReportAgent
            report_agent = ReportAgent(memory, model)
            report_agent.generate_summary(report_path)
            
        else: # Task 1
            print("[Report] Using Standard Report Agent...")
            from ui_report.report_agent_task1 import ReportAgent
            report_agent = ReportAgent(memory, model)
            
            # 新版逻辑：计算状态参数
            missing_targets = "Unknown"
            if hasattr(agent, '_get_current_aks_targets'):
                missing_targets = agent._get_current_aks_targets()
            
            if hasattr(agent, 'all_targets_found') and agent.all_targets_found:
                final_status = "SUCCESS"
                final_action = "report"
                print("[Pipeline] ✅ Mission Complete.")
            else:
                final_status = "INCOMPLETE"
                final_action = "alert"
                print(f"[Pipeline] ⚠️ Mission Incomplete. Missing: [{missing_targets}].")
            
            report_agent.generate_summary(
                report_path, 
                final_action=final_action, 
                mission_status=final_status, 
                missing_targets=missing_targets
            )

        return report_path


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", help="Video source")
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--camera-device", default="/dev/video0")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--max-events", type=int, default=-1)
    parser.add_argument("--target-text", help="Task prompt (Task 0) or Description (Task 1)")
    parser.add_argument("--target-image")
    parser.add_argument("--realtime", action="store_true")
    
    args = parser.parse_args()

    # 1. 设置视频源
    video_source = args.source
    if args.camera:
        video_source = args.camera_device
    if not video_source and not args.camera:
        print("Warning: Defaulting to '0'")
        video_source = "0"

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    memory_file = output / "memory" / "working_memory.json"
    
    # 2. 初始化 Qwen 模型 (公共且唯一的资源)
    print(">>> Initializing Intelligence Core (Qwen2.5-VL)...")
    model = QwenVLService(
        model_repo=str(Path("~/jpy/Qwen_quan/Qwen2.5-VL-3B-Instruct-AWQ-Int4").expanduser()),
        download_with_modelscope=False,
    )

    # 3. [交互式] 任务选择
    print("\n" + "="*50)
    print(" 🤖 GO2 VLM Pipeline 任务选择器")
    print("="*50)
    print(" [0]Task 0: 单目标搜索 (_task0 版本)")
    print(" [1]Task 1: 安全组件状态机 (标准版本)")
    print("="*50)
    
    while True:
        try:
            sel = input("请输入任务编号 [0 或 1]: ").strip()
            if sel in ["0", "1"]:
                break
            print("输入无效，请输入 0 或 1。")
        except KeyboardInterrupt:
            sys.exit(0)
    
    # 4. 根据任务选择，初始化对应的 MemoryService 实例
    if memory_file.exists():
        memory_file.unlink() # 清理旧记忆

    if sel == "0":
        # 使用别名 MemoryService_Task0 实例化
        memory_instance = MemoryService_Task0(memory_file)
        # 5. 路由
        report = run_task_0(
            video_source, args.output, args.max_events, 
            args.target_text, args.target_image, args.realtime, args.camera, 
            model, memory_instance # 传入实例化后的对象
        )
    else:
        # 使用别名 MemoryService_Task1 实例化
        memory_instance = MemoryService_Task1(memory_file)
        # 5. 路由
        report = run_task_1(
            video_source, args.output, args.max_events, 
            args.target_text, args.target_image, args.realtime, args.camera, 
            model, memory_instance # 传入实例化后的对象
        )

    print(f"\n[System] Report ready: {report}")