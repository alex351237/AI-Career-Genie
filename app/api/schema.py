"""
Author: alex august
Date    :2026/11/12 10:50
describe:API 请求 / 响应模型
"""
import re
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

SESSION_ID_PATTERN = r'^[A-Za-z0-9_-]{1,64}$'
_SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)

T = TypeVar('T')


class ApiResponse(BaseModel, Generic[T]):
    """统一响应结构"""
    code: int = 0
    message: str = 'ok'
    data: T | None = None


class ChatRequest(BaseModel):
    """同步 / 流式问答请求"""
    question: str = Field(..., min_length=1, max_length=2000, description='用户问题')
    session_id: str | None = Field(
        default=None,
        description='会话 ID；不传或传空字符串时由服务端生成',
    )

    enable_web_search: bool = Field(
        default=False,
        description='知识库证据不足时是否尝试联网补充',
    )

    @field_validator('question')
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError('question 不能为空')
        return value

    @field_validator('session_id')
    @classmethod
    def _validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if not _SESSION_ID_RE.fullmatch(value):
            raise ValueError('session_id 仅允许 1~64 位字母、数字、下划线和连字符')
        return value


class ChatData(BaseModel):
    """一次真实 QA/RAG 工作流调用的结果。"""
    answer: str
    source: Literal['rag', 'llm_direct', 'general', 'web_augmented', 'system']
    session_id: str
    latency_ms: float
    cached: bool = False
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fallback_used: bool = False
    memory_saved: bool = False
    persistence_error: str | None = None


class HistoryMessage(BaseModel):
    role: str
    content: str


class SessionHistoryData(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


class ClearHistoryData(BaseModel):
    session_id: str
    deleted: int


class HealthData(BaseModel):
    status: Literal['up', 'degraded']
    version: str
    uptime_seconds: float
    dependencies: dict[str, Literal['up', 'down']]


class ResumeReviewCreated(BaseModel):
    """简历评审任务创建结果。"""
    id: UUID
    status: Literal['pending']


class ResumeReviewData(BaseModel):
    """当前用户可见的简历评审状态与结果。"""
    id: UUID
    status: Literal['pending', 'processing', 'done', 'failed']
    weighted_score: float | None = None
    structured_data: dict[str, Any] | None = None
    scores: list[dict[str, Any]] | None = None
    issues: list[dict[str, Any]] | None = None
    summary: dict[str, Any] | None = None
    fallback_used: bool = False
    error_msg: str = ''
    created_at: datetime
    updated_at: datetime
