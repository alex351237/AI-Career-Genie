"""
Author: alex august
Date    :2026/11/12 10:58
describe:
"""
from __future__ import annotations

from typing import Any

from fastapi import Request

from app.api.exceptions import AppError, ErrorCode


def get_qa_system(request: Request) -> Any | None:
    """获取应用启动时编译好的 QA LangGraph。"""
    return getattr(request.app.state, 'qa_system', None)


def require_qa_system(qa_system: Any | None) -> Any:
    """依赖不可用时返回明确的 503，而不是在路由中触发属性错误。"""
    if qa_system is None:
        raise AppError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            '问答系统未初始化，请检查应用启动日志',
            503,
        )
    return qa_system