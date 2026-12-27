# AI Career Genie（AI 求职助手）

一个面向求职场景的 AI 多智能体应用，围绕简历评审、求职知识问答和模拟面试构建可扩展的 Agent 工作流。

项目采用 FastAPI 提供 Web 服务，使用 LangChain / LangGraph 编排模型调用与业务流程，并结合 PostgreSQL、Milvus 和 Redis 实现业务数据持久化、向量检索与缓存。

> **开发状态：** 当前仓库仍在开发中。部分模块已有独立工作流或基础代码，但统一调度、接口接入和端到端启动流程尚未完成。本文会区分现有能力与规划能力，避免将设计目标误认为已交付功能。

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
| 简历评审 | PDF 文本提取、简历结构化、六维评分、问题诊断和综合评价 | 工作流开发中 |
| 求职知识问答 | 文档加载、向量存储、BM25 检索、缓存与会话相关基础代码 | 模块整合中 |
| 模拟面试 | 面试状态、提示词和 LangGraph 工作流 | 工作流开发中 |
| 用户认证 | JWT、Refresh Token、Redis 令牌管理及 PostgreSQL 用户查询 | 基础模块，尚未接入主应用 |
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

`app/modules/cv_analyser_generator/` 使用状态图组织简历处理流程，输出结构化简历、各维度得分、加权总分、问题清单和综合评价。

简历优化建议应仅基于用户提供的内容，不应编造工作经历、学历、技能或业绩。当前文件上传与下载节点使用本地文件模式，MinIO 对接尚未完成。

### 求职知识问答

`app/services/` 提供文档处理与向量存储基础能力，`app/modules/info_support/` 包含 BM25 检索、缓存和数据访问代码，`app/modules/qa/` 包含问答工作流。

目标问答流程为：文档加载与分块 → 向量写入 → 混合检索与重排 → 基于证据生成回答。当前这些代码仍需统一数据模型和依赖配置后才能形成完整的端到端流程。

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

编辑 `.env`，填写数据库密码、Redis 密码、模型 API Key 和 JWT 密钥。不要直接提交真实凭据。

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

> 启动前请先处理“当前已知问题”中列出的初始化脚本路径及配置整合问题。

### 4. 初始化数据与模型

数据库表结构位于 `scripts/sql/init_db.sql`。模型默认路径在 `app/config.py` 中定义，包括：

```text
models/BAAI/bge-m3
models/BAAI/bge-reranker-v2-m3
models/classifier/query-classifier-finetuned
```

请根据实际模型文件位置修改配置。知识库脚本涉及数据写入，执行前应确认文件路径、数据库及集合配置。

### 5. 启动应用

应用入口为 `app.main:app`，目标启动命令为：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

当前分支需要先解决入口依赖与配置问题，不能直接视为可端到端运行的版本。启动后可访问：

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
| `JWT_SECRET_KEY` | JWT 签名密钥，应使用足够长的随机字符串 |
| `TAVILY_API_KEY`、`ANYSEARCH_API_KEY` | Web 搜索服务凭据 |
| `MILVUS_HOST`、`MILVUS_PORT` | Milvus 连接信息 |

所有密钥和数据库密码都应保存在本地环境变量或安全的密钥管理系统中，不得提交到代码仓库。

## 接口与页面

主应用当前声明了健康检查、会话历史和静态页面路由。统一消息、简历上传、模拟面试等接口尚未完成接入，最终路径和请求模型应以 `app/api/` 及运行后的 `/docs` 为准。

后续接口设计将遵循以下原则：

- 使用统一、明确的资源路径和请求模型。
- 流式响应采用 SSE，并明确事件类型与结束状态。
- 简历与会话数据按用户隔离，避免越权访问。
- 优化建议由用户确认后使用，不自动覆盖原始简历。

## 开发路线

### 近期

- 修复应用入口、配置和数据库访问层的不一致。
- 完成简历评审、知识问答和模拟面试的接口接入。
- 统一 PostgreSQL 数据访问，清理遗留的 MySQL 与 `backend` 命名。
- 完善文档解析、知识库构建和检索流程。
- 增加单元测试、集成测试和启动自检。

### 后续

- 实现统一 Supervisor、Guardrail 和工作流循环限制。
- 增加多轮会话、SSE 事件协议和模型用量统计。
- 接入文件对象存储、权限校验和全链路可观测性。
- 规划职位匹配与薪酬推荐能力。
- 在明确测试环境、数据模型和指标后进行压力测试，不预设未经验证的并发承诺。

## 当前已知问题

以下问题来自当前源码与配置的直接检查，需要在端到端运行前处理：

1. `app/main.py` 引用了仓库中不存在的 `main.IntegratedQASystem`，问答系统初始化会进入降级分支。
2. `app/config.py` 与 `app/api/` 的部分配置字段命名和定义不一致，`API_PREFIX` 等配置尚未统一定义。
3. `app/api/history.py` 中部分运行时依赖被注释，函数注解和依赖调用仍需修复。
4. PostgreSQL 是当前主配置，但健康检查与问答数据访问代码仍包含 MySQL 实现。
5. 部分 `scripts/` 脚本仍导入 `backend` 包，且引用当前仓库不存在的模块，需要迁移到 `app` 包及现有模块。
6. `docker-compose.yml` 将初始化脚本挂载为 `./scripts/init_db.sql`，实际文件位于 `./scripts/sql/init_db.sql`。
7. `app/api/login.py` 等认证代码尚未在主应用中注册，不能视为已开放的登录接口。

## 隐私与使用说明

简历和会话数据可能包含敏感个人信息。部署与使用时应遵循最小必要原则，限制日志中的个人信息，配置访问控制、数据保留与删除策略，并确认第三方模型调用的数据传输方式符合适用法律法规和平台要求。

AI 生成的简历评价、知识问答和面试反馈仅供求职准备参考，不构成录用、薪酬或职业决策保证。重要内容应由用户核实，系统不得编造用户未提供的个人经历或成果。

本项目用于技术学习与自研实践。使用第三方模型、数据集、文档或依赖时，应遵守相应许可证与服务条款。
