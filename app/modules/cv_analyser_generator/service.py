"""简历评审任务创建、执行与失败状态管理。"""

import asyncio

from sqlalchemy import text

from app.config import config
from app.core.exceptions import FileParseError
from app.core.logger import logger
from app.dependencies import async_session_factory
from app.modules.cv_analyser_generator.graph import build_resume_graph
from app.modules.cv_analyser_generator.state import ResumeState


async def create_resume_review(
        review_id: str,
        tenant_id: str,
        student_id: str,
        pdf_storage_path: str,
) -> None:
    """在工作流执行前创建评审记录。"""
    async with async_session_factory() as session:
        async with session.begin():
            result = await session.execute(
                text(
                    '''
                    INSERT INTO resume_reviews
                        (id, tenant_id, student_id, pdf_minio_path, status)
                    VALUES
                        (:review_id, :tenant_id, :student_id, :pdf_storage_path, 'pending')
                    '''
                ),
                {
                    'review_id': review_id,
                    'tenant_id': tenant_id,
                    'student_id': student_id,
                    'pdf_storage_path': pdf_storage_path,
                },
            )
            if result.rowcount != 1:
                raise RuntimeError(f'创建评审记录失败: {review_id}')


async def _mark_processing(review_id: str, tenant_id: str, student_id: str) -> None:
    async with async_session_factory() as session:
        async with session.begin():
            result = await session.execute(
                text(
                    '''
                    UPDATE resume_reviews
                       SET status = 'processing', error_msg = ''
                     WHERE id = :review_id
                       AND tenant_id = :tenant_id
                       AND student_id = :student_id
                       AND status = 'pending'
                    '''
                ),
                {
                    'review_id': review_id,
                    'tenant_id': tenant_id,
                    'student_id': student_id,
                },
            )
            if result.rowcount != 1:
                raise LookupError(f'待执行评审记录不存在: {review_id}')


async def _mark_failed(
        review_id: str,
        tenant_id: str,
        student_id: str,
        error_message: str,
) -> None:
    async with async_session_factory() as session:
        async with session.begin():
            result = await session.execute(
                text(
                    '''
                    UPDATE resume_reviews
                       SET status = 'failed', error_msg = :error_msg
                     WHERE id = :review_id
                       AND tenant_id = :tenant_id
                       AND student_id = :student_id
                    '''
                ),
                {
                    'review_id': review_id,
                    'tenant_id': tenant_id,
                    'student_id': student_id,
                    'error_msg': error_message[:1000],
                },
            )
            if result.rowcount != 1:
                raise LookupError(f'无法更新评审失败状态: {review_id}')


async def run_resume_review(
        review_id: str,
        tenant_id: str,
        student_id: str,
        pdf_local_path: str,
) -> None:
    """执行评审工作流，并保证异常最终写入 failed 状态。"""
    try:
        await _mark_processing(review_id, tenant_id, student_id)
        graph = build_resume_graph()
        initial_state = ResumeState(
            review_id=review_id,
            tenant_id=tenant_id,
            student_id=student_id,
            pdf_minio_path=pdf_local_path,
            pdf_local_path=pdf_local_path,
            fallback_used=False,
        )
        async with asyncio.timeout(config.resume_review_timeout):
            await graph.ainvoke(initial_state)
    except FileParseError as e:
        logger.warning(f'resume_review.invalid_pdf | review_id={review_id} | {e}')
        await _mark_failed(review_id, tenant_id, student_id, str(e))
    except TimeoutError:
        logger.warning(f'resume_review.timeout | review_id={review_id}')
        await _mark_failed(review_id, tenant_id, student_id, '简历评审超时，请稍后重试。')
    except Exception as e:
        logger.error(f'resume_review.failed | review_id={review_id} | {e}', exc_info=True)
        await _mark_failed(review_id, tenant_id, student_id, '简历评审执行失败，请稍后重试。')
