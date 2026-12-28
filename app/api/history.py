"""基于 QA LangGraph 检查点的租户隔离会话历史接口。"""

from fastapi import APIRouter, Depends, Path
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text

from app.api.dependencies import get_qa_system, require_qa_system
from app.api.exceptions import AppError, ErrorCode
from app.api.schema import (
    ApiResponse,
    ClearHistoryData,
    HistoryMessage,
    SESSION_ID_PATTERN,
    SessionHistoryData,
)
from app.config import config
from app.core.logger import logger
from app.core.memory import build_config, generate_thread_id
from app.dependencies import async_session_factory, get_current_user

router = APIRouter(prefix='/sessions', tags=['会话历史'])
SessionId = Path(..., pattern=SESSION_ID_PATTERN, description='会话 ID')


def _identity(current_user: dict, session_id: str) -> tuple[str, str, str, dict]:
    student_id = current_user['user_id']
    tenant_id = current_user.get('tenant_id') or config.default_tenant_id
    return student_id, tenant_id, generate_thread_id(student_id, session_id, tenant_id), build_config(
        student_id, session_id, tenant_id
    )


@router.get(
    '/{session_id}/history',
    response_model=ApiResponse[SessionHistoryData],
    summary='获取当前用户的会话历史',
)
async def get_history(
    session_id: str = SessionId,
    current_user: dict = Depends(get_current_user),
    qa_system=Depends(get_qa_system),
) -> ApiResponse[SessionHistoryData]:
    graph = require_qa_system(qa_system)
    _, _, _, graph_config = _identity(current_user, session_id)
    try:
        snapshot = await graph.aget_state(graph_config)
    except Exception as exc:
        logger.error(f'api.history_read_failed | session={session_id} | {exc}', exc_info=True)
        raise AppError(ErrorCode.DEPENDENCY_UNAVAILABLE, '暂时无法读取会话历史', 503) from exc

    values = getattr(snapshot, 'values', {}) or {}
    messages = [
        HistoryMessage(
            role='user' if isinstance(message, HumanMessage) else 'assistant',
            content=str(message.content),
        )
        for message in values.get('messages', [])
        if isinstance(message, HumanMessage | AIMessage)
    ]
    return ApiResponse(data=SessionHistoryData(session_id=session_id, messages=messages))


@router.delete(
    '/{session_id}/history',
    response_model=ApiResponse[ClearHistoryData],
    summary='清空当前用户的会话历史',
)
async def clear_history(
    session_id: str = SessionId,
    current_user: dict = Depends(get_current_user),
    qa_system=Depends(get_qa_system),
) -> ApiResponse[ClearHistoryData]:
    graph = require_qa_system(qa_system)
    student_id, tenant_id, thread_id, graph_config = _identity(current_user, session_id)
    checkpointer = getattr(graph, 'checkpointer', None)
    if checkpointer is None:
        raise AppError(ErrorCode.DEPENDENCY_UNAVAILABLE, '会话检查点不可用', 503)

    try:
        snapshot = await graph.aget_state(graph_config)
        existed = bool((getattr(snapshot, 'values', {}) or {}).get('messages'))
        await checkpointer.adelete_thread(thread_id)
        async with async_session_factory() as session:
            async with session.begin():
                await session.execute(
                    text(
                        'DELETE FROM qa_sessions WHERE thread_id = :thread_id '
                        'AND tenant_id = :tenant_id AND student_id = :student_id'
                    ),
                    {'thread_id': thread_id, 'tenant_id': tenant_id, 'student_id': student_id},
                )
    except Exception as exc:
        logger.error(f'api.history_clear_failed | session={session_id} | {exc}', exc_info=True)
        raise AppError(ErrorCode.DEPENDENCY_UNAVAILABLE, '暂时无法清空会话历史', 503) from exc

    return ApiResponse(data=ClearHistoryData(session_id=session_id, deleted=int(existed)))
