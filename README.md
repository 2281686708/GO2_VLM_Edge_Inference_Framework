# 🏆 灵嗅 (GO2_VLM)：端侧智能安防巡检 Agent

**懂人话、会思考、有记忆的 Unitree Go2 机器狗具身智能系统**

本项目是面向 Jetson 边缘计算平台的 VLM Agent 解决方案。基于 **Qwen2.5-VL-3B-Instruct-Int4 (AWQ)**，我们构建了全离线、低延迟的感知-决策系统，彻底解决了传统巡检机器人**认知僵化、记忆缺失、算力受限**和**数据隐私**四大核心难题。

---

## ✨ 核心功能与技术亮点

本 Agent 系统支持两种模式，并通过创新的异步架构和鲁棒决策机制实现端侧智能。

### 模式概览
| 模式 | 核心目标 | 解决的关键问题 | 关键技术 |
| :--- | :--- | :--- | :--- |
| **Task 0: 开放语义搜索** | 听懂模糊指令，自主寻找目标。 | **认知行为断层** (传统机器人缺乏灵活性)。 | **语义视觉伺服** (无需 BBox)、VLM 动作链。 |
| **Task 1: 标准合规巡检** | 执行多目标、可追溯的标准化检查。 | **上下文记忆缺失** (重复搜索、缺乏证据链)。 | **Prompt 递减状态机**、OCR 文本锚定、闭环取证。 |

### 四大工程创新
1. **🚀 分层异步感知架构：** 设计 **Motion Gate** + **CLIP (AKS自适应评分)** 联合过滤的**漏斗式前端**，将高频视频流稀疏化为高价值语义事件，是端侧实现低延迟推理的关键。
2. **🧠 动态记忆与决策校正：** 引入 **Prompt 递减状态机**模拟“划清单”式记忆，结合**语义否决 (Veto Check)** 机制，显著提高决策鲁棒性。
3. **⚖️ 语义驱动的鲁棒控制：** 实现**语义视觉伺服**，Agent 直接解析 Qwen 的模糊方位语义（如 Left/Center），实现机器狗的主动逼近，消除对不稳定 Bounding Box 的依赖。
4. **🛡️ 全离线与数据主权：** 核心模型在 Jetson Orin NX 上**全离线部署**，所有推理和数据存储在本地完成，确保敏感工业场景的**数据不出域**。

---

## ⚙️ 环境配置与部署 (NVIDIA Jetson Orin NX)

本项目推荐在 NVIDIA Jetson Orin NX (16GB) 设备上部署。

### Step 1: 准备基础环境
1. 确保您的 Jetson 设备已安装 **JetPack (CUDA/cuDNN)** 和 **Miniconda**。
2. **机器人底层通讯：** 请**参考宇树官方文档 https://support.unitree.com/home/zh/developer/Quick_start**，确保机器人底层控制 SDK , 摄像头 和 通讯环境已正确配置。

### Step 2: 克隆项目与安装依赖
```bash
# 1. 克隆项目
git clone [https://github.com/Aurorajiang17/GO2_VLM.git](https://github.com/Aurorajiang17/GO2_VLM.git)
cd GO2_VLM

# 2. 创建 Conda 环境 (推荐 Python 3.10)
conda create -n your_env python=3.10.19 -y
conda activate your_env

# 3. 安装 Python 依赖
pip install -r requirements.txt
````

**注意：** `torch` 和 `torchvision` 版本已锁定，请确保它们与您的 Jetson CUDA 版本兼容。

### Step 3: 模型下载与配置

本项目依赖于 **Qwen2.5-VL-3B-Instruct (AWQ-Int4)** 量化模型。

1.  请从 Hugging Face 或 ModelScope 下载模型权重。
2.  将模型放置在本地路径（例如：`your_models/qwen-vl-3b-int4`）。
3.  修改 `agent/mllm_service/service.py` 文件，更新 `model_repo` 路径: 
```python
model_repo: str = "../your_models/Qwen2.5-VL-3B-Instruct-AWQ-Int4"
```
4.  修改 `run_pipeline.py` 文件,更改 main方法中` model_repo`路径:
```python
      model = QwenVLService(
        model_repo=str(Path("../your_models/Qwen2.5-VL-3B-Instruct-AWQ-Int4").expanduser()),
        download_with_modelscope=False,
    )
```
5. 下载 CLIP 模型：请从 Hugging Face 下载 openai/clip-vit-base-patch32 模型权重。
6.将模型放置在本地路径（例如：../your_models/clip-vit-base-patch32）
7.修改 `video_processor_task0.py`和 `video_processor_task1.py`中的LOCAL_CLIP_PATH.
```python
LOCAL_CLIP_PATH = "../your_models/clip-vit-base-patch32"
```
-----

## 🚀 快速启动

在运行之前，请确保您已遵循**宇树官方文档 https://support.unitree.com/home/zh/developer/Quick_start **的指引，安全地初始化了机器人控制客户端，并成功获取到机械狗的摄像头数据。


### 1\. 调试用(输入本地视频来模拟机械狗摄像头的实时视频流输入,采取 realtime 模式, source 请换成本地视频路径)

```bash
# 
python run_pipeline.py --source data/hallway.mp4 --output artifacts/temp --realtime 
```
### 2\. 机械狗用(机械狗摄像头的实时视频流输入,采取 realtime 模式, 增加--网卡参数)

```bash
# 
python run_pipeline.py --source"http://192.168.8.111:8082/stream.m1pg --realtime --output artifacts/temp
```
### 3\. 结果查看

任务运行结束后，系统将在项目根目录自动生成 `mission_report_final.md`，包含巡检emp时间线、VLM 叙事概览以及所有关键快照证据(输出在artifacts/temp的相对路径下)。

-----

## 🏗️ 项目架构概述 (供开发者参考)

  - `agent/`: 核心 Agent 决策逻辑和任务实现 (`realtime_agent_task0/1.py`)。
  - `perception/`: 视频流处理、事件生成、以及**分层异步感知前端**实现。
  - `video_processor/`: 核心算法实现，包括 `aks_scorer_task0/1.py`。
  - `memory/`: 全局记忆和事件存储服务。
  - `tools/`: Agent 可调用的工具集 (如机器人底层控制 `robot.py`)。
  - `ui_report/`: 结构化报告生成模块。

