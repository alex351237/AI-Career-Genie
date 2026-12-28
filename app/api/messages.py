"""真实 QA / RAG 工作流 HTTP 接口。"""

import time
from uuid import uuid4

from fastapi import APIRouter, Depends
from langchain_core.messages import HumanMessage

from app.api.dependencies import get_qa_system, require_qa_system
from app.api.exceptions import AppError, ErrorCode
from app.api.schema import ApiResponse, ChatData, ChatRequest
from app.config import config
from app.core.logger import logger
from app.core.memory import build_config
from app.dependencies import get_current_user

router = APIRouter(prefix='/messages', tags=['知识问答'])


@router.post(
    '',
    response_model=ApiResponse[ChatData],
    summary='发送问题并执行 QA / RAG 工作流',
)
async def send_message(
    payload: ChatRequest,
    current_user: dict = Depends(get_current_user),
    qa_system=Depends(get_qa_system),
) -> ApiResponse[ChatData]:
    graph = require_qa_system(qa_system)
    session_id = payload.session_id or uuid4().hex
    student_id = current_user['user_id']
    tenant_id = current_user.get('tenant_id') or config.default_tenant_id
    started_at = time.perf_counter()

    initial_state = {
        'messages': [HumanMessage(content=payload.question)],
        'student_id': student_id,
        'tenant_id': tenant_id,
        'session_id': session_id,
        'enable_web_search': payload.enable_web_search,
        'fallback_used': False,
    }
    try:
        result = await graph.ainvoke(
            initial_state,
            config=build_config(student_id, session_id, tenant_id),
        )
    except Exception as exc:
        logger.error(f'api.qa_failed | session={session_id} | {exc}', exc_info=True)
        raise AppError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            '问答服务暂时不可用，请检查模型与检索服务后重试',
            503,
        ) from exc

    structured = result.get('structured_output') or {}
    answer = str(result.get('answer') or structured.get('answer') or '').strip()
    if not answer:
        logger.error(f'api.qa_empty_answer | session={session_id}')
        raise AppError(ErrorCode.INTERNAL_ERROR, '问答工作流未生成回答', 500)

    answer_mode = str(result.get('answer_mode') or structured.get('answer_mode') or 'system')
    allowed_modes = {'rag', 'llm_direct', 'general', 'web_augmented', 'system'}
    if answer_mode not in allowed_modes:
        answer_mode = 'system'
    sources = result.get('sources') or structured.get('sources') or []
    confidence = float(result.get('confidence') or structured.get('confidence') or 0.0)
    data = ChatData(
        answer=answer,
        source=answer_mode,
        session_id=session_id,
        latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
        sources=[str(source) for source in sources if str(source).strip()],
        confidence=max(0.0, min(1.0, confidence)),
        fallback_used=bool(result.get('fallback_used', False)),
        memory_saved=bool(result.get('memory_saved', False)),
        persistence_error=result.get('persistence_error'),
    )
    return ApiResponse(data=data)
