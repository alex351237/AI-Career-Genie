"""FAQ 的 PostgreSQL 异步数据访问。"""

import csv
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import config
from app.core.logger import logger
from app.dependencies import async_session_factory


class PostgreSQLClient:
    """基于项目统一异步会话的 FAQ 数据访问客户端。"""

    def __init__(self, tenant_id: str | None = None):
        self.tenant_id = tenant_id or config.default_tenant_id

    async def ping(self) -> bool:
        async with async_session_factory() as session:
            await session.execute(text('SELECT 1'))
        return True

    async def create_table(self) -> None:
        """为独立初始化场景建表；完整部署仍应执行 scripts/sql/init_db.sql。"""
        async with async_session_factory() as session:
            async with session.begin():
                await session.execute(text('''
                    CREATE TABLE IF NOT EXISTS faq (
                        id           BIGSERIAL PRIMARY KEY,
                        tenant_id    VARCHAR(64) NOT NULL DEFAULT 'tenant_default',
                        subject_name VARCHAR(100) NOT NULL DEFAULT '',
                        question     TEXT NOT NULL,
                        answer       TEXT NOT NULL,
                        created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (tenant_id, question)
                    )
                '''))
        logger.debug('FAQ 数据表检查完成')

    async def insert_data(self, csv_path: str | Path) -> bool:
        """从包含“学科名称、问题、答案”表头的 CSV 幂等导入 FAQ。"""
        records: list[dict[str, str]] = []
        with Path(csv_path).open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            required_columns = {'学科名称', '问题', '答案'}
            if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
                raise ValueError('FAQ CSV 必须包含“学科名称、问题、答案”三列')
            for row in reader:
                question = (row.get('问题') or '').strip().lower()
                answer = (row.get('答案') or '').strip()
                if not question or not answer:
                    continue
                records.append({
                    'tenant_id': self.tenant_id,
                    'subject_name': (row.get('学科名称') or '').strip(),
                    'question': question,
                    'answer': answer,
                })

        if not records:
            logger.warning(f'CSV 文件没有可导入的 FAQ 数据: {csv_path}')
            return False

        try:
            async with async_session_factory() as session:
                async with session.begin():
                    await session.execute(text('''
                        INSERT INTO faq (tenant_id, subject_name, question, answer)
                        VALUES (:tenant_id, :subject_name, :question, :answer)
                        ON CONFLICT (tenant_id, question) DO UPDATE
                           SET subject_name = EXCLUDED.subject_name,
                               answer = EXCLUDED.answer,
                               updated_at = NOW()
                    '''), records)
            logger.info(f'成功批量导入 {len(records)} 条问答数据')
            return True
        except SQLAlchemyError as e:
            logger.error(f'FAQ 数据批量插入失败: {e}', exc_info=True)
            raise

    async def fetch_questions(self) -> list[str]:
        try:
            async with async_session_factory() as session:
                result = await session.execute(
                    text('SELECT question FROM faq WHERE tenant_id = :tenant_id ORDER BY id'),
                    {'tenant_id': self.tenant_id},
                )
                return [question for (question,) in result.fetchall() if question]
        except SQLAlchemyError as e:
            logger.error(f'FAQ 问题查询失败: {e}', exc_info=True)
            return []

    async def fetch_answer(self, question: str) -> str | None:
        try:
            async with async_session_factory() as session:
                result = await session.execute(
                    text('''
                        SELECT answer FROM faq
                         WHERE tenant_id = :tenant_id AND question = :question
                         LIMIT 1
                    '''),
                    {'tenant_id': self.tenant_id, 'question': question},
                )
                row = result.fetchone()
                return row[0] if row else None
        except SQLAlchemyError as e:
            logger.error(f'FAQ 答案获取失败: {e}', exc_info=True)
            return None
