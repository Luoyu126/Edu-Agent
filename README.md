# ChronosTutor（时间感知多 Agent 教学系统）

本项目实现了一个可运行的 ChronosTutor Demo：在固定时间预算内，使用 Supervisor 协调 Planner / Evaluator / Tutor，动态调节教学节奏与路径。

当前版本重点在后端调度与评估逻辑，前端用于演示与可视化验证。

## 一、当前项目目录（核心部分）

```text
Edu-Agent/
├── api/                         # FastAPI 服务层
│   ├── app.py                   # API 入口（含 lifespan）
│   ├── schemas.py               # 请求/响应模型
│   ├── session_manager.py       # 会话状态管理、后台计时、日志落盘
│   └── routes/
│       └── tutor.py             # start/turn/turn-stream/state/log/end 接口
│
├── config/
│   ├── settings.py              # 时间阈值、BKT 参数、LLM 配置
│   └── prompts.py               # Supervisor/Tutor/Evaluator Prompt 模板
│
├── data/
│   ├── knowledge_graph/         # JSON 知识图谱（概念与前置关系）
│   └── tests/                   # 测试场景数据
│
├── src/
│   ├── agents/
│   │   ├── supervisor.py        # LLM 驱动 Supervisor（含规则 fallback）
│   │   ├── supervisor_models.py # SupervisorDecision 结构化输出模型
│   │   ├── planner.py           # 路径规划（可 LLM 微调）
│   │   ├── evaluator.py         # 评估（客观题BKT、简答题LLM评分+BKT）
│   │   └── tutor.py             # Tutor 生成（支持流式）
│   ├── core/
│   │   ├── state.py             # ChronosState 与时间推进工具
│   │   ├── knowledge_graph.py   # 图谱查询与路径规划
│   │   ├── mastery_model.py     # BKT 模型与混合更新策略
│   │   └── rhythm_controller.py # 节奏控制基础函数
│   ├── graph/
│   │   └── workflow.py          # LangGraph 工作流
│   └── utils/
│       ├── llm_client.py        # OpenAI 兼容客户端（含流式）
│       └── logger.py            # JSONL 会话日志
│
├── web/                         # React + Vite 前端
│   ├── src/App.tsx              # 对话区/状态面板/日志面板
│   └── src/api/client.ts        # 普通请求 + SSE 流式请求
│
├── tests/                       # 单元测试 + 集成测试
├── scripts/
│   ├── dev.py                   # 一键启动前后端
│   └── run_api.py               # 仅启动后端 API
└── logs/
    ├── sessions/*.jsonl         # 每轮事件日志
    └── summaries/*.json         # 会话总结
```

## 二、已实现的主要功能

### 1) 多 Agent 协同（核心）
- **Supervisor（LLM 驱动）**：根据时间、掌握度、路径、近期行为做结构化决策
  - 输出 `next_mode / next_agent / reason / adjust_path / skip_current`
  - LLM 异常时自动 fallback 到规则策略，保证系统可用
- **Planner**：根据掌握度规划路径，并支持 LLM 对路径顺序做受控微调
- **Evaluator**：
  - 客观题：纯 BKT 贝叶斯更新
  - 简答题：LLM 评分（0-1）后映射到 BKT 更新
- **Tutor**：按模式生成教学引导，支持流式输出

### 2) 时间系统
- 会话开始即启动倒计时（真实时间 `time.monotonic`）
- 后台线程持续更新剩余时间（即使用户不提交消息）
- 前端每秒轮询状态，实时显示倒计时

### 3) API 与前端联动
- API：
  - `POST /api/session/start`
  - `POST /api/session/{id}/turn`
  - `POST /api/session/{id}/turn/stream`（SSE 流式）
  - `GET /api/session/{id}/state`
  - `GET /api/session/{id}/log`
  - `POST /api/session/{id}/end`
- 前端支持：
  - 会话开始/结束
  - 发送回答并接收 Tutor 流式回复
  - 查看当前模式、路径、掌握度、剩余时间、会话日志

### 4) 日志与可追踪性
- 每轮交互写入 `logs/sessions/*.jsonl`
- 会话结束生成 summary `logs/summaries/*.json`
- `SupervisorDecision.reason` 可用于观察模式切换依据

## 三、运行方式

### 一键启动（推荐）
```bash
uv run python scripts/dev.py
```

启动后访问：
- 前端: [http://127.0.0.1:5173](http://127.0.0.1:5173)
- 后端: [http://127.0.0.1:8000](http://127.0.0.1:8000)

### 分开启动
```bash
# 后端
uv run python scripts/run_api.py

# 前端
cd web
npm install
npm run dev
```

### 测试
```bash
uv run pytest tests/
```

## 四、环境变量说明

先复制模板：
```bash
cp .env.example .env
```

关键项：
- `OPENAI_API_KEY`：模型服务密钥
- `OPENAI_BASE_URL`：OpenAI 兼容网关地址
- `MODEL_NAME`：模型名（例如 `deepseek-v4-flash`）
- `OPENAI_TIMEOUT_SECONDS`：超时秒数

## 五、当前状态（对齐进度）

- Phase 0-5：已完成并落地
- Phase 6：已以 Web Demo 替代 CLI 版本
- Phase 7：测试体系持续完善中（当前核心测试已可用）

## 六、后续上 GPU 集群的建议（简要）

- 将推理模型服务独立部署成 OpenAI 兼容 API（网关/服务发现）
- 在 `.env` 中切换 `OPENAI_BASE_URL` 与 `MODEL_NAME`，无需改业务代码
- 建议加：
  - 请求限流与重试
  - 推理超时与熔断
  - 结构化日志上报（便于线上排障）
