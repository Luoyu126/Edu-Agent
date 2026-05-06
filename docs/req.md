# ChronosTutor 项目开发 Prompt

## 项目概述

请根据附件《ChronosTutor：时间感知型学习Agent_函评材料.pdf》中的系统设计，实现一个完整的ChronosTutor Demo原型系统。该系统是一个时间感知型苏格拉底学习Agent，核心特点是将时间作为第一性约束，动态监控剩余时间与用户掌握度，实现多模态教学节奏的自动切换。

## 核心参考文档

**附件**: `陈蕴毅_ChronosTutor：时间感知型学习Agent_函评材料.pdf`

请仔细阅读该文档，重点关注:
- 第3章 系统设计与实现（架构、知识图谱、掌握度模型、节奏控制算法）
- 第3.5节 LangGraph状态机定义（ChronosState结构）
- 第4章 实验设计（评价指标、对比基线）

## 项目工程结构

请按以下结构组织项目:

```text
chronos_tutor/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖列表
├── .env.example                 # 环境变量模板（API Key配置）
│
├── config/
│   ├── __init__.py
│   ├── settings.py              # 系统配置（时间阈值、模式触发条件等）
│   └── prompts.py               # 所有Agent的Prompt模板
│
├── data/
│   ├── __init__.py
│   ├── knowledge_graph/
│   │   ├── concepts.json        # 概念节点数据
│   │   └── prerequisites.json   # 前置依赖关系数据
│   └── tests/
│       └── test_scenarios.json  # 测试场景数据
│
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── supervisor.py        # 调度Agent（Supervisor）- 时间监控+模式决策
│   │   ├── tutor.py             # 教学Agent（苏格拉底导师）
│   │   ├── planner.py           # 规划Agent（路径规划器）
│   │   └── evaluator.py         # 诊断Agent（掌握度评估器）
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── state.py             # ChronosState状态定义
│   │   ├── knowledge_graph.py   # 知识图谱管理（Neo4j/JSON版本）
│   │   ├── mastery_model.py     # BKT掌握度计算模型
│   │   └── rhythm_controller.py # 节奏控制算法
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   └── workflow.py          # LangGraph工作流定义
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py            # 日志记录（记录实验数据）
│       └── validators.py        # 输入输出验证
│
├── tests/
│   ├── __init__.py
│   ├── test_state.py            # 状态管理测试
│   ├── test_mastery.py          # 掌握度模型测试
│   ├── test_rhythm.py           # 节奏控制测试
│   ├── test_knowledge_graph.py  # 知识图谱测试
│   └── test_integration.py      # 集成测试
│
├── scripts/
│   ├── demo_cli.py              # 命令行Demo入口
│   └── run_experiment.py        # 实验运行脚本
│
└── logs/                        # 运行日志存储目录
    └── .gitkeep
技术栈要求
Python 3.10+

LangGraph: 状态机编排（Supervisor多Agent模式）

LangChain: 基础组件（如需要）

OpenAI SDK 或 兼容API（支持GPT-4/GPT-3.5，建议配置国内代理）

可选依赖: Neo4j（初期可用JSON模拟，后期替换）

开发步骤（分阶段实现）
Phase 0: 项目初始化
任务:

创建上述项目目录结构

生成 requirements.txt，包含:

text
langgraph>=0.2.0
langchain>=0.3.0
langchain-openai>=0.2.0
openai>=1.0.0
python-dotenv>=1.0.0
pydantic>=2.0.0
pytest>=8.0.0
生成 .env.example:

text
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
创建 config/settings.py，包含默认配置:

总时间预算: 1800秒（30分钟）

模式触发阈值:

加速模式: time_progress > 0.5 AND mastery < 0.3

补救模式: time_progress < 0.5 AND mastery < 0.2

总结模式: time_progress > 0.8 AND mastery < 0.5

BKT参数初始值: 猜测概率=0.2, 失误概率=0.1

验收标准:

运行 python -c "import src; print('OK')" 无报错

运行 pytest tests/ 通过所有占位测试

Phase 1: 状态管理与核心数据结构
任务:

实现 src/core/state.py 中的 ChronosState（参照函评3.5节）

ChronosState结构定义:

python
from typing import TypedDict, Dict, List, Literal

class ChronosState(TypedDict):
    # 时间相关
    total_time: int
    remaining_time: int
    elapsed_time: int
    # 学习目标
    target_concept: str
    current_concept: str
    # 掌握度
    mastery_score: Dict[str, float]
    global_mastery: float
    # 节奏模式
    pacing_mode: Literal["normal", "accelerated", "remedial", "wrap_up"]
    # 学习路径
    learning_path: List[str]
    # 对话历史
    dialogue_history: List[Dict[str, str]]
    # 教学脚本索引
    script_index: int
实现 src/core/rhythm_controller.py 节奏控制算法（参照函评3.4节）:

函数: decide_mode(time_progress: float, global_mastery: float) -> str

实现四种模式的触发逻辑

实现路径压缩算法: compress_path(path: List[str], target: str, threshold: float) -> List[str]

验收标准:

运行 tests/test_state.py 测试状态创建和更新

运行 tests/test_rhythm.py 测试所有模式触发条件:

正常模式: 默认状态

加速模式: time_progress=0.6, mastery=0.2 → 应返回 "accelerated"

补救模式: time_progress=0.3, mastery=0.15 → 应返回 "remedial"

总结模式: time_progress=0.85, mastery=0.4 → 应返回 "wrap_up"

Phase 2: 知识图谱构建（JSON版本）
任务:

实现 src/core/knowledge_graph.py:

类 KnowledgeGraph

方法: get_prerequisites(concept) -> List[str] 获取前置概念

方法: get_difficulty(concept) -> float 获取难度系数

方法: get_core_idea(concept) -> str 获取核心直觉（用于加速模式）

方法: plan_path(start: str, target: str, mastery: Dict) -> List[str] 规划学习路径

创建 data/knowledge_graph/concepts.json:
以"导数的几何意义"为目标，构建5-10个核心概念:

函数 (难度0.3)

极限 (难度0.5)

切线 (难度0.4)

割线 (难度0.3)

导数定义 (难度0.6)

导数的几何意义 (难度0.7)

创建 data/knowledge_graph/prerequisites.json:

定义前置依赖关系

示例: 导数 ← 极限 (weight 0.9), 极限 ← 函数 (weight 0.8)

验收标准:

运行 tests/test_knowledge_graph.py 测试:

能正确获取"导数的几何意义"的前置概念链

路径规划返回正确顺序

根据掌握度跳过已掌握概念

Phase 3: BKT掌握度评估模型
任务:

实现 src/core/mastery_model.py:

类 BKTMasteryModel

参数: guess_prob = 0.2, slip_prob = 0.1, learn_rate = 0.3

方法: update(mastery_prior: float, is_correct: bool) -> float 更新单个概念

方法: compute_global_mastery(mastery_scores: Dict, concept_weights: Dict) -> float 计算全局掌握度（参照函评3.3节公式）

提供一个LLM辅助的置信度评估: assess_confidence(user_response: str, concept: str) -> float

实现简化版更新公式（函评中提到）:
new_mastery = old_mastery * alpha + answer_confidence * (1 - alpha)

初始设置 alpha = 0.7

验收标准:

运行 tests/test_mastery.py 测试:

回答正确 → 掌握度上升

回答错误 → 掌握度下降

多次正确 → 掌握度收敛到接近1.0

global_mastery 计算正确

Phase 4: 多Agent实现（LangGraph Supervisor模式）
任务:

实现 src/agents/tutor.py:

苏格拉底导师Agent

接收当前模式和当前概念

根据不同模式采用不同的教学策略（Prompt体现）

实现 src/agents/planner.py:

路径规划Agent

接收掌握度，动态调整学习路径

实现 src/agents/evaluator.py:

掌握度评估Agent

调用BKT模型更新掌握度

实现 src/agents/supervisor.py:

调度Agent（元级）

监控时间进度和掌握度

决定何时切换模式

协调其他Agent执行

实现 src/graph/workflow.py:

使用 create_supervisor 构建多Agent系统

定义节点间的流转逻辑

添加 Checkpointer 支持状态持久化

验收标准:

运行集成测试，验证多Agent能正常协作

Supervisor能根据时间/掌握度正确切换模式

Phase 5: Prompt模板设计与实现
任务:
在 config/prompts.py 中定义所有Prompt:

Supervisor Prompt:

text
你是ChronosTutor的时间感知调度器。
当前时间进度: {time_progress}
当前全局掌握度: {global_mastery}
当前模式: {current_mode}

根据以下规则决策教学模式:
- 正常模式: 默认，按计划教学
- 加速模式: 时间进度>0.5且掌握度<0.3 → 通知tutor压缩内容
- 补救模式: 时间进度<0.5但掌握度极低(<0.2) → 回溯前置概念
- 总结模式: 时间进度>0.8且掌握度<0.5 → 停止新概念，进入总结

输出格式: {"mode": "normal/accelerated/remedial/wrap_up", "reason": "..."}
Tutor Prompt（苏格拉底导师）:

text
你是苏格拉底导师。当前教学模式: {mode}
当前教学概念: {concept}
核心直觉: {core_idea}

教学策略:
- normal: 通过提问引导用户思考，逐步讲解概念
- accelerated: 直接给出核心直觉，用直观例子说明，跳过证明
- remedial: 回溯前置概念 {prerequisite}，强化基础
- wrap_up: 停止新知识，绘制知识结构图，总结性提问

禁止直接给出答案，应通过提问引导用户思考。
Evaluator Prompt（用于LLM辅助置信度评估）:

text
根据用户对"{concept}"的回答，评估用户的理解程度（0-1）:
用户回答: {user_response}

只输出一个0-1之间的数字，表示置信度。
验收标准:

所有Prompt变量能被正确格式化

Tutor在不同模式下输出风格有明显差异

Phase 6: 命令行Demo与日志系统
任务:

实现 scripts/demo_cli.py:

命令行交互界面

显示倒计时

显示当前教学模式

显示当前概念

接收用户输入

调用LangGraph工作流

30分钟后显示掌握报告

实现 src/utils/logger.py:

记录每次交互: 时间戳、模式、用户输入、Agent回复、掌握度变化

实验结束后生成JSON格式日志

验收标准:

能通过命令行完整运行30分钟教学会话

日志文件正确生成在 logs/ 目录

会话结束后显示掌握雷达图（文本版）

Phase 7: 测试与验证
任务:

编写各模块的单元测试

编写集成测试，模拟完整教学流程

创建测试场景 data/tests/test_scenarios.json:

快速学习场景（用户及时回答）

学习困难场景（用户频繁答错）

捣乱场景（用户离题）

验收标准:

pytest tests/ 全部通过

能模拟不同用户类型，验证模式切换逻辑

重要提醒
先实现最简单的功能，再逐步完善: Phase 0-3 可以使用mock LLM，Phase 4开始接入真实API

代码中要有详细的注释，特别是核心算法部分

初期先使用JSON模拟知识图谱，Neo4j作为后续优化项

注意记录实验数据，日志格式要便于后续分析

遇到任何不确定的设计，优先参考函评材料的描述

最终交付物
完成所有Phase后，请确保:

整个项目可以在 python scripts/demo_cli.py 成功运行

运行 pytest tests/ 所有测试通过

README.md 包含:

项目简介

安装步骤

运行说明

环境变量配置说明

代码风格规范，符合PEP 8