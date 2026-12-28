"""基于 PostgreSQL FAQ 和 Redis 缓存的异步 BM25 检索。"""

import numpy as np
from rank_bm25 import BM25Okapi

from app.core.logger import logger
from app.modules.info_support.qa_cache import RedisClient
from app.modules.info_support.qa_db import PostgreSQLClient
from app.modules.info_support.qa_utils import preprocess_text


class BM25Searcher:
    """基于 BM25 算法的文本相似度检索器。"""

    def __init__(
        self,
        redis_client: RedisClient,
        postgres_client: PostgreSQLClient,
        min_score_threshold: float = 8.0,
    ):
        self.redis_client = redis_client
        self.postgres_client = postgres_client
        self.min_score_threshold = min_score_threshold
        self.tenant_id = postgres_client.tenant_id
        self.bm25: BM25Okapi | None = None
        self.questions: list[list[str]] = []
        self.original_questions: list[str] = []

    @classmethod
    async def create(
        cls,
        redis_client: RedisClient,
        postgres_client: PostgreSQLClient,
        min_score_threshold: float = 8.0,
    ) -> 'BM25Searcher':
        instance = cls(redis_client, postgres_client, min_score_threshold)
        await instance.reload()
        return instance

    async def reload(self) -> None:
        """重新加载当前租户的语料；数据库失败时保留空模型并允许上层降级。"""
        original_key = self.redis_client.scoped_key('original_questions', self.tenant_id)
        tokenized_key = self.redis_client.scoped_key('tokenized_questions', self.tenant_id)

        original_questions = await self.redis_client.get_data(original_key) or []
        tokenized_questions = await self.redis_client.get_data(tokenized_key) or []

        if not original_questions or not tokenized_questions:
            logger.debug('BM25 语料库缓存未命中，正在从 PostgreSQL 加载...')
            original_questions = await self.postgres_client.fetch_questions()
            tokenized_questions = [preprocess_text(question) for question in original_questions]
            if original_questions:
                await self.redis_client.set_data(original_key, original_questions)
                await self.redis_client.set_data(tokenized_key, tokenized_questions)

        if not original_questions or len(original_questions) != len(tokenized_questions):
            logger.warning('当前租户没有可用的 FAQ 语料，BM25 引擎保持空置')
            self.original_questions = []
            self.questions = []
            self.bm25 = None
            return

        self.original_questions = original_questions
        self.questions = tokenized_questions
        self.bm25 = BM25Okapi(self.questions)
        logger.debug(f'BM25 模型初始化完成，共加载 {len(self.original_questions)} 条问答语料')

    async def search(self, query: str, score_threshold: float | None = None) -> tuple[str | None, bool]:
        """返回（标准答案, 是否需要继续走后续问答流程）。"""
        if not isinstance(query, str) or not query.strip():
            logger.warning('无效的查询参数')
            return None, False

        threshold = self.min_score_threshold if score_threshold is None else score_threshold
        cached_answer = await self.redis_client.get_answer(query, self.tenant_id)
        if cached_answer is not None:
            return str(cached_answer), False

        # 小语料库的 BM25 IDF 可能为负，精确问题应优先直接命中标准答案。
        normalized_query = ' '.join(query.strip().lower().split())
        exact_question = next(
            (question for question in self.original_questions
             if ' '.join(question.strip().lower().split()) == normalized_query),
            None,
        )
        if exact_question is not None:
            answer = await self.postgres_client.fetch_answer(exact_question)
            if answer is not None:
                await self.redis_client.set_answer(exact_question, answer, tenant_id=self.tenant_id)
                return str(answer), False

        if not self.bm25 or not self.original_questions:
            logger.warning('BM25 模型未加载语料，交由后续问答流程处理')
            return None, True

        try:
            query_tokens = preprocess_text(query)
            if not query_tokens:
                return None, True

            scores = self.bm25.get_scores(query_tokens)
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            if best_score >= threshold:
                matched_question = self.original_questions[best_idx]
                answer = await self.redis_client.get_answer(matched_question, self.tenant_id)
                if answer is None:
                    answer = await self.postgres_client.fetch_answer(matched_question)
                if answer is not None:
                    await self.redis_client.set_answer(matched_question, answer, tenant_id=self.tenant_id)
                    return str(answer), False

            logger.info(f'BM25 未找到高可信答案，最高得分为: {best_score:.2f} (阈值: {threshold})')
        except Exception as e:
            logger.error(f'BM25 检索过程发生异常: {e}', exc_info=True)

        return None, True


# 保留原公开别名，避免已有调用方失效。
BM25Search = BM25Searcher
