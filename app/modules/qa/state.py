"""
state - 知识问答相关数据结构

Author: alex august
Version: 0.0.1
"""
from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class QAState(TypedDict, total=False):
    """智能问答 Agent 的状态定"""

    # 消息历史
    messages: Annotated[list[BaseMessage], add_messages]

    # 请求上下文
    student_id:  str                 # 用户 ID
    tenant_id:   str                 # 租户 ID（多租户隔离）
    session_id:  str                 # 会话 ID（用于构造 thread_id）

    # Query 处理中间结果
    original_query:    str           # 用户原始输入，全程不变
    query_type:        str           # GENERAL / PRECISE / VAGUE / BROAD
    rewritten_queries: list[str]     # BROAD 分支：Multi-Query 改写后的子 Query 列表
    hyde_document:     str | None    # VAGUE 分支：HyDE 生成的假设文档文本

    # 检索与精排结果
    ranked_chunks:      list[dict]   # BGEReranker 精排后的 Top-K chunk
    confidence:         float        # 精排置信度 [0, 1]
    is_high_confidence: bool         # confidence >= 0.75
    web_search_results: list[dict]   # Web Search MCP 返回结果（低置信度时填充）

    # 生成结果与控制标记
    answer:            str           # 最终回答文本
    sources:           list[str]     # 来源标注列表（高置信度 RAG 时填充）
    answer_mode:       str           # 'rag' / 'llm_direct'
    existing_summary:  str | None    # 当前会话的历史摘要
    should_summarize:  bool          # 是否触发摘要压缩
    enable_web_search: bool          # 开启时低置信度时先走 Web Search 再兜底

    fallback_used:     bool          # 是否触发了降级处理
    structured_output: dict | None   # 最终输出的结构化数据
    memory_saved:      bool          # 会话摘要是否成功持久化
    persistence_error: str | None    # 持久化失败原因，供调用方提示和监控
