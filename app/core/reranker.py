"""QA 工作流与 Milvus 混合检索之间的惰性异步适配层。"""

import asyncio
from dataclasses import dataclass
from typing import Any

from app.core.logger import logger
from app.services.vector_store import VectorStore


@dataclass(slots=True)
class RankedDocument:
    """问答节点使用的稳定检索结果结构。"""

    content: str
    score: float
    metadata: dict[str, Any]


_vector_store: VectorStore | None = None
_initialization_lock = asyncio.Lock()
_search_lock = asyncio.Lock()


async def _get_vector_store() -> VectorStore:
    """首次检索时再加载本地模型，避免阻塞应用启动。"""
    global _vector_store
    if _vector_store is not None:
        return _vector_store
    async with _initialization_lock:
        if _vector_store is None:
            _vector_store = await asyncio.to_thread(VectorStore)
    return _vector_store


async def retrieve(
    query: str,
    tenant_id: str,
    recall_top_k: int = 20,
    rerank_top_k: int = 3,
) -> tuple[list[RankedDocument], float]:
    """在指定租户内执行混合检索和重排，并返回最高归一化置信度。"""
    clean_query = query.strip()
    clean_tenant = tenant_id.strip()
    if not clean_query:
        raise ValueError('检索问题不能为空')
    if not clean_tenant:
        raise ValueError('检索租户不能为空')
    if recall_top_k < 1 or rerank_top_k < 1:
        raise ValueError('检索数量必须大于 0')

    store = await _get_vector_store()
    # 本地 BGE 模型与同步 Milvus 客户端按串行方式复用，避免并发推理争用。
    async with _search_lock:
        documents = await asyncio.to_thread(
            store.hybrid_search_with_rerank,
            clean_query,
            clean_tenant,
            recall_top_k,
            rerank_top_k,
        )

    ranked = [
        RankedDocument(
            content=document.page_content,
            score=float(document.metadata.get('rerank_score', 0.0)),
            metadata=dict(document.metadata),
        )
        for document in documents
    ]
    confidence = max((item.score for item in ranked), default=0.0)
    logger.debug(
        f'retriever.done | tenant={clean_tenant} | results={len(ranked)} | confidence={confidence:.4f}'
    )
    return ranked, confidence
