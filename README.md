# AI Career Genie（AI 求职助手）

一个面向求职场景的 AI 多智能体应用，围绕简历评审、求职知识问答和模拟面试构建可扩展的 Agent 工作流。

项目采用 FastAPI 提供 Web 服务，使用 LangChain / LangGraph 编排模型调用与业务流程，并结合 PostgreSQL、Milvus 和 Redis 实现业务数据持久化、向量检索与缓存。

> **开发状态：** 用户登录与令牌刷新、求职知识问答、简历评审已接入本地开发 API 和前端工作台；模拟面试、统一调度及真实外部服务端到端验证仍在完善。本文会区分现有能力与规划能力，避免将设计目标误认为已交付功能。

## 目录

- [功能范围](#功能范围)
- [架构设计](#架构设计)
- [技术栈](#技术栈)
- [目录结构](#目录结构)
- [核心模块](#核心模块)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [接口与页面](#接口与页面)
- [开发路线](#开发路线)
- [当前已知问题](#当前已知问题)
- [隐私与使用说明](#隐私与使用说明)

## 功能范围

| 模块 | 当前代码中的能力 | 状态 |
| --- | --- | --- |
| 简历评审 | PDF 上传、长文本分段提取、六维评分、问题诊断、综合评价和状态查询 | 本地 API 与前端已接入 |
| 求职知识问答 | QA 工作流、混合检索与重排适配、PostgreSQL FAQ、BM25、异步缓存和租户隔离 | 本地 API 与前端已接入，需配置知识库和模型 |
| 模拟面试 | 面试状态、提示词和 LangGraph 工作流 | 工作流开发中 |
| 用户认证 | JWT、Refresh Token 原子轮换、Redis 令牌管理及 PostgreSQL 用户查询 | 登录、刷新、退出和前端会话恢复已接入 |
| 统一 Agent 调度 | 根据意图路由至不同求职 Agent | 规划中 |
| 职位匹配与薪酬推荐 | 职位匹配、薪酬参考 | 后续规划 |

## 架构设计

### 目标架构

系统计划采用模块化单体架构，由统一 Supervisor 识别用户意图，并将请求路由到对应的垂直业务 Agent。

```text
Web 前端
   │
   ▼
FastAPI
   │
   ▼
Supervisor（规划）
   ├── 简历评审 Agent
   ├── 求职知识问答 Agent
   └── 模拟面试 Agent
   │
   ├── PostgreSQL：用户、简历评审、面试与会话数据
   ├── Milvus：知识文档向量索引
   ├── Redis：缓存与令牌数据
   └── LLM 服务：DeepSeek / OpenAI 兼容接口
```

### 简历评审工作流

当前 `cv_analyser_generator` 模块已定义以下 LangGraph 节点：

```text
START
  │
  ▼
文件处理（当前为本地文件模式）
  │
  ▼
PDF 文本提取
  │
  ▼
简历信息结构化
  │
  ▼
六维度并行评审
  │
  ▼
问题诊断与优先级排序
  │
  ▼
综合评价生成
  │
  ▼
评审结果保存
  │
  ▼
END
```

六个评审维度及其权重如下：

| 评审维度 | 权重 | 关注点 |
| --- | ---: | --- |
| 项目深度 | 30% | 量化数据、技术选型、个人贡献和难点解决 |
| 技术匹配度 | 25% | 技术栈与目标岗位的匹配程度 |
| 表达规范性 | 15% | 表达结构、语言规范和歧义控制 |
| 简历结构 | 15% | 模块完整性、排版逻辑和信息密度 |
| 量化程度 | 10% | 性能、业务成果等量化指标 |
| 真实可信度 | 5% | 表述合理性与时间线一致性 |

## 技术栈

| 层级 | 主要技术 |
| --- | --- |
| 运行环境 | Python 3.12+ |
| Web 服务 | FastAPI、Uvicorn、Pydantic |
| Agent 编排 | LangChain、LangGraph |
| 模型接入 | DeepSeek、OpenAI 兼容接口 |
| 业务数据库 | PostgreSQL、SQLAlchemy、asyncpg |
| 向量数据库 | Milvus、pymilvus |
| 缓存与令牌管理 | Redis |
| 文档解析 | PyMuPDF、python-docx，以及项目内的文档加载器 |
| 检索与重排 | BM25、BGE-M3、BGE Reranker |
| 前端 | HTML、CSS、JavaScript |
| 测试 | pytest、pytest-asyncio |
| 基础设施 | Docker Compose、MinIO、etcd、Attu |

> 源码使用了 Python 3.12 的 f-string 语法，因此建议使用 Python 3.12 或更高版本，而不是 Python 3.11。

## 目录结构

```text
AI-Career-Genie/
├── README.md
├── requirements.txt          # Python 依赖
├── docker-compose.yml       # 基础设施编排
├── .env.example             # 环境变量模板
├── app/
│   ├── main.py              # FastAPI 应用入口
│   ├── config.py            # 应用配置
│   ├── dependencies.py      # 公共依赖
│   ├── api/                 # HTTP 接口与数据模型
│   ├── core/                # LLM、安全、日志、重试等基础能力
│   ├── frontend/            # 静态前端页面
│   ├── modules/
│   │   ├── cv_analyser_generator/  # 简历评审工作流
│   │   ├── info_support/           # 知识检索与缓存
│   │   ├── interview/              # 模拟面试工作流
│   │   └── qa/                     # 问答工作流
│   └── services/            # 文档处理与向量存储
└── scripts/
    ├── sql/init_db.sql      # PostgreSQL 表结构初始化
    ├── build_knowledge_base.py
    ├── init_milvus.py
    ├── seed_user_data.py
    ├── seed_exam_data.py
    └── verify_env.py
```

## 核心模块

### 简历评审

`app/modules/cv_analyser_generator/` 使用状态图组织简历处理流程，输出结构化简历、各维度得分、加权总分、问题清单和综合评价。`service.py` 负责创建评审记录、执行超时控制和失败状态更新，`app/api/resumes.py` 提供认证后的上传与查询接口。

长简历会分段提取后合并，扫描版或文本过少的 PDF 会明确标记为失败。部分模型步骤降级时会保存 `fallback_used=true`，核心步骤全部失败时不会生成虚假的正常报告。简历建议仅基于用户提供的内容，不应编造经历或成果。当前文件使用本地存储，MinIO 对接尚未完成。

### 求职知识问答

`app/services/` 提供文档处理与向量存储基础能力，`app/modules/info_support/` 包含 BM25 检索、缓存和数据访问代码，`app/modules/qa/` 包含问答工作流。

目标问答流程为：文档加载与分块 → 向量写入 → 混合检索与重排 → 基于证据生成回答。FAQ 数据访问已迁移到 PostgreSQL，Redis 调用已全部异步化，缓存与向量检索包含租户隔离；主应用初始化的 `qa_system` 直接使用 `app/modules/qa/` 工作流，并优先使用 PostgreSQL Checkpointer。`app/core/reranker.py` 将 QA 节点与 `VectorStore` 连接，模型在首次检索时惰性加载，避免阻塞应用启动。

问答接口和前端对话均已接入真实工作流，支持会话历史读取与清空。检索或模型基础设施未配置时，接口会明确返回错误或在可继续的情况下降级为通用回答，不伪造知识库命中。统一意图分类器、MCP 客户端和建库核心仍待补齐；已有 Milvus 集合必须迁移到当前统一 Schema 后才能写入和检索。

### 模拟面试

`app/modules/interview/` 包含面试状态、提示词、节点和状态图。数据库初始化脚本中也定义了面试问题与面试会话表。

### 提示词管理

各业务模块在独立文件中维护提示词：

- 简历评审：`app/modules/cv_analyser_generator/system_prompts.py`
- 模拟面试：`app/modules/interview/prompts.py`
- 通用问答：`app/modules/qa/prompts.py`

提示词应约束模型区分事实与建议；知识库证据不足时，应明确说明资料不足，不应生成无依据的确定结论。

## 快速开始

### 环境要求

- Python 3.12+
- Docker 与 Docker Compose
- DeepSeek 和 OpenAI 兼容接口的凭据
- 本地 Embedding、Reranker 和意图分类模型文件（如启用对应功能）

### 1. 创建虚拟环境并安装依赖

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 激活虚拟环境：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填写数据库密码、Redis 密码、模型 API Key 和 JWT 密钥。`JWT_SECRET_KEY` 必须是至少 32 字节的随机值，示例密钥会被拒绝。生产环境必须设置 `APP_ENV=production` 和 `REFRESH_TOKEN_COOKIE_SECURE=true`。不要直接提交真实凭据。

### 3. 准备基础设施

项目提供 PostgreSQL、Redis、Milvus、etcd、MinIO 和 Attu 的 Docker Compose 配置：

```bash
docker compose up -d
```

默认端口如下：

| 服务 | 宿主机端口 |
| --- | ---: |
| PostgreSQL | 5433 |
| Redis | 6379 |
| Milvus | 19531 |
| Attu | 30000 |

> 启动前请确认 `.env` 中的数据库、Redis 和模型配置正确，并查看“当前已知问题”中尚未完成的模块整合事项。

### 4. 初始化数据与模型

数据库表结构位于 `scripts/sql/init_db.sql`。模型默认路径在 `app/config.py` 中定义，包括：

```text
models/BAAI/bge-m3
models/BAAI/bge-reranker-v2-m3
models/classifier/query-classifier-finetuned
```

请根据实际模型文件位置修改配置。向量集合初始化与建库脚本如下：

```bash
python scripts/init_milvus.py                    # 创建或校验集合，不删除已有数据
python scripts/init_milvus.py --recreate         # 仅在确认备份后使用，会清空集合
python scripts/build_knowledge_base.py data/docs # 按目录加载、切割、嵌入并写入 Milvus
```

建库脚本复用 `VectorStore` 的统一 Schema 与租户隔离写入，执行前应确认文档目录、BGE 模型文件及 Milvus 服务已就绪。

### 5. 启动应用

应用入口为 `app.main:app`，目标启动命令为：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

安装依赖并准备好基础设施后，可访问：

- 前端页面：`http://127.0.0.1:8000/`
- OpenAPI 文档：`http://127.0.0.1:8000/docs`
- 健康检查：`http://127.0.0.1:8000/api/health`

## 配置说明

`.env.example` 中未注释的字段是应用当前要求的必填项：

| 配置项 | 说明 |
| --- | --- |
| `DB_USER`、`DB_PASSWORD` | PostgreSQL 用户名与密码 |
| `DB_HOST`、`DB_PORT`、`DB_NAME` | PostgreSQL 连接信息，默认值见 `app/config.py` |
| `REDIS_PASSWORD` | Redis 密码 |
| `REDIS_HOST`、`REDIS_PORT`、`REDIS_DB` | Redis 连接信息 |
| `DEEPSEEK_API_KEY` | DeepSeek API Key |
| `OPENAI_API_KEY` | OpenAI 兼容接口 API Key |
| `JWT_SECRET_KEY` | JWT 签名密钥，至少 32 字节且不能使用示例值 |
| `APP_ENV` | `development`、`test` 或 `production`，默认为开发环境 |
| `REFRESH_TOKEN_COOKIE_SECURE` | 生产环境必须为 `true` |
| `LOGIN_RATE_LIMIT_ATTEMPTS`、`LOGIN_RATE_LIMIT_WINDOW_SECONDS` | 登录限流次数与窗口，默认 5 次 / 300 秒 |
| `REFRESH_RATE_LIMIT_ATTEMPTS`、`REFRESH_RATE_LIMIT_WINDOW_SECONDS` | 刷新限流次数与窗口，默认 20 次 / 60 秒 |
| `TAVILY_API_KEY`、`ANYSEARCH_API_KEY` | Web 搜索服务凭据 |
| `MILVUS_HOST`、`MILVUS_PORT` | Milvus 连接信息 |
| `MINIO_ROOT_USER`、`MINIO_ROOT_PASSWORD` | MinIO 凭据（Milvus 依赖），本地默认 `minioadmin`，生产环境必须修改 |

所有密钥和数据库密码都应保存在本地环境变量或安全的密钥管理系统中，不得提交到代码仓库。

## 接口与页面

主应用注册了健康检查、用户认证、知识问答、会话历史、简历评审和静态页面路由。主要接口如下：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/login` | 登录并获取 Access Token，通过 HttpOnly Cookie 写入 Refresh Token |
| `POST` | `/api/refresh` | 原子轮换 Refresh Token 并签发新 Access Token |
| `POST` | `/api/logout` | 删除 Refresh Token 并将当前 Access Token 加入黑名单 |
| `GET` | `/api/me` | 查询当前认证用户及其最新角色、租户状态 |
| `POST` | `/api/messages` | 执行真实 QA / RAG 工作流，返回回答、模式、来源和置信度 |
| `GET` | `/api/sessions/{session_id}/history` | 读取当前用户在指定会话中的问答历史 |
| `DELETE` | `/api/sessions/{session_id}/history` | 清空当前用户指定会话的检查点和摘要 |
| `POST` | `/api/resumes/reviews` | 以 `multipart/form-data` 上传字段 `resume`，创建评审任务 |
| `GET` | `/api/resumes/reviews/{review_id}` | 查询当前用户的评审状态与结果 |

问答、会话历史和简历接口均需要 `Authorization: Bearer <access_token>`，并按 JWT 中的用户和租户隔离数据。上传文件必须是 20 MB 以内的 PDF。任务通过 FastAPI `BackgroundTasks` 执行，适用于本地开发；生产环境仍需替换为可恢复、可重试的持久化任务队列。前端登录页支持令牌自动刷新与退出，问答和简历工作台不再使用本地模拟回答；模拟面试接口尚未接入。

后续接口设计将遵循以下原则：

- 使用统一、明确的资源路径和请求模型。
- 流式响应采用 SSE，并明确事件类型与结束状态。
- 简历与会话数据按用户隔离，避免越权访问。
- 优化建议由用户确认后使用，不自动覆盖原始简历。

## 开发路线

### 近期

- 为简历评审和知识问答补充真实模型、数据库与向量库集成测试。
- 完成模拟面试的接口接入。
- 补齐问答意图分类器和 MCP 客户端；当前分别以规则分类和明确降级替代。
- 增加单元测试、集成测试和启动自检。

### 后续

- 实现统一 Supervisor、Guardrail 和工作流循环限制。
- 增加多轮会话、SSE 事件协议和模型用量统计。
- 接入文件对象存储、权限校验和全链路可观测性。
- 规划职位匹配与薪酬推荐能力。
- 在明确测试环境、数据模型和指标后进行压力测试，不预设未经验证的并发承诺。

## 当前已知问题

以下问题来自当前源码与配置的直接检查，需要在端到端运行前处理：

1. 问答意图分类器和 MCP 客户端尚未实现；当前使用规则分类，并在对应能力不可用时明确降级。知识库建库脚本已接入 `VectorStore`，但真实 RAG 运行仍需配置 Milvus、本地 BGE-M3 / Reranker 模型和可用 LLM 凭据。
2. 已有旧版 Milvus 集合需要备份后迁移到包含租户、文档版本和来源字段的新 Schema；`init_milvus.py --recreate` 会直接删除旧集合，执行前必须自行备份。
3. 真实 BGE-M3 / Reranker 模型文件、训练数据集与旧 MySQL 数据未随仓库提供，需要在部署环境单独准备或迁移。
4. 简历评审使用进程内后台任务，服务重启后的任务恢复与重试仍需持久化任务队列支持。
5. 扫描版 PDF 当前会返回明确的 OCR 提示，尚未在评审工作流中自动执行 OCR。

## 隐私与使用说明

简历和会话数据可能包含敏感个人信息。部署与使用时应遵循最小必要原则，限制日志中的个人信息，配置访问控制、数据保留与删除策略，并确认第三方模型调用的数据传输方式符合适用法律法规和平台要求。

AI 生成的简历评价、知识问答和面试反馈仅供求职准备参考，不构成录用、薪酬或职业决策保证。重要内容应由用户核实，系统不得编造用户未提供的个人经历或成果。

本项目用于技术学习与自研实践。使用第三方模型、数据集、文档或依赖时，应遵守相应许可证与服务条款。
