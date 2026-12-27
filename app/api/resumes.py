"""简历评审上传与结果查询接口。"""

import asyncio
import json
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile
from sqlalchemy import text

from app.api.exceptions import AppError, ErrorCode
from app.api.schema import ApiResponse, ResumeReviewCreated, ResumeReviewData
from app.config import config
from app.dependencies import async_session_factory, get_current_user
from app.modules.cv_analyser_generator.service import create_resume_review, run_resume_review

router = APIRouter(prefix='/resumes', tags=['简历评审'])


async def _save_pdf(resume: UploadFile, destination: Path) -> None:
    """限制文件大小并校验 PDF 文件头，再保存到受控目录。"""
    if resume.filename and Path(resume.filename).suffix.lower() != '.pdf':
        raise AppError(ErrorCode.INVALID_PARAMS, '仅支持 PDF 简历', 400)

    content = await resume.read(config.max_pdf_size + 1)
    await resume.close()
    if len(content) > config.max_pdf_size:
        raise AppError(ErrorCode.INVALID_PARAMS, 'PDF 文件不能超过 20 MB', 400)
    if not content.startswith(b'%PDF-'):
        raise AppError(ErrorCode.INVALID_PARAMS, '文件内容不是有效的 PDF', 400)

    destination.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(destination.write_bytes, content)


@router.post(
    '/reviews',
    response_model=ApiResponse[ResumeReviewCreated],
    status_code=202,
    summary='上传 PDF 并创建简历评审任务',
)
async def create_review(
        background_tasks: BackgroundTasks,
        resume: UploadFile = File(...),
        current_user: dict = Depends(get_current_user),
) -> ApiResponse[ResumeReviewCreated]:
    review_id = str(uuid4())
    tenant_id = current_user.get('tenant_id') or config.default_tenant_id
    student_id = current_user['user_id']
    destination = config.resume_upload_dir / tenant_id / f'{review_id}.pdf'

    try:
        await _save_pdf(resume, destination)
        await create_resume_review(
            review_id=review_id,
            tenant_id=tenant_id,
            student_id=student_id,
            pdf_storage_path=str(destination),
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    background_tasks.add_task(
        run_resume_review,
        review_id=review_id,
        tenant_id=tenant_id,
        student_id=student_id,
        pdf_local_path=str(destination),
    )
    return ApiResponse(data=ResumeReviewCreated(id=review_id, status='pending'))


@router.get(
    '/reviews/{review_id}',
    response_model=ApiResponse[ResumeReviewData],
    summary='查询当前用户的简历评审结果',
)
async def get_review(
        review_id: UUID,
        current_user: dict = Depends(get_current_user),
) -> ApiResponse[ResumeReviewData]:
    tenant_id = current_user.get('tenant_id') or config.default_tenant_id
    async with async_session_factory() as session:
        result = await session.execute(
            text(
                '''
                SELECT id, status, weighted_score, structured_data, scores,
                       issues, summary, fallback_used, error_msg, created_at, updated_at
                  FROM resume_reviews
                 WHERE id = :review_id
                   AND tenant_id = :tenant_id
                   AND student_id = :student_id
                '''
            ),
            {
                'review_id': str(review_id),
                'tenant_id': tenant_id,
                'student_id': current_user['user_id'],
            },
        )
        row = result.mappings().fetchone()

    if row is None:
        raise AppError(ErrorCode.NOT_FOUND, '评审记录不存在', 404)

    data = dict(row)
    for field in ('structured_data', 'scores', 'issues', 'summary'):
        if isinstance(data.get(field), str):
            data[field] = json.loads(data[field])
    return ApiResponse(data=ResumeReviewData.model_validate(data))
