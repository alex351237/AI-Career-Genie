"""带租户隔离、文档版本管理和来源信息的 Milvus 向量存储。"""

import hashlib
import math
from typing import Any

from langchain_core.documents import Document
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from pymilvus.model.reranker import BGERerankFunction

from app.config import config
from app.core.logger import logger

_REQUIRED_FIELDS = {
    'id', 'text', 'dense_vector', 'sparse_vector', 'parent_id', 'parent_content',
    'timestamp', 'tenant_id', 'document_key', 'document_id', 'chunk_id', 'source_location',
}


def _doc_from_hit(hit: dict[str, Any]) -> Document:
    text = hit['text']
    return Document(
        page_content=hit.get('parent_content', text),
        metadata={
            'timestamp': hit.get('timestamp', ''),
            'parent_id': hit.get('parent_id', ''),
            'parent_content': hit.get('parent_content', text),
            'document_id': hit.get('document_id', ''),
            'document_key': hit.get('document_key', ''),
            'source_location': hit.get('source_location') or '未知来源',
        },
    )


def _get_unique_parent_docs(child_chunks: list[Document]) -> list[Document]:
    seen_parent_ids: set[str] = set()
    unique_parent_docs: list[Document] = []
    for chunk in child_chunks:
        parent_id = chunk.metadata.get('parent_id', '')
        parent_content = chunk.metadata.get('parent_content', chunk.page_content)
        dedup_key = parent_id or parent_content
        if dedup_key and dedup_key not in seen_parent_ids:
            metadata = chunk.metadata.copy()
            metadata.pop('parent_content', None)
            unique_parent_docs.append(Document(page_content=parent_content, metadata=metadata))
            seen_parent_ids.add(dedup_key)
    return unique_parent_docs


def _parse_sparse_row(sparse_matrix, index: int) -> dict[int, float]:
    row = sparse_matrix[index]
    if hasattr(row, 'tocoo'):
        coo = row.tocoo()
        return {int(col): float(val) for col, val in zip(coo.col, coo.data)}
    if hasattr(row, 'col') and hasattr(row, 'data'):
        return {int(col): float(val) for col, val in zip(row.col, row.data)}
    return {}


def _escape_filter_string(value: str) -> str:
    return value.replace('\\', '\\\\').replace('"', '\\"')


def _storage_id(tenant_id: str, chunk_id: str) -> str:
    return hashlib.sha256(f'{tenant_id}\0{chunk_id}'.encode('utf-8')).hexdigest()


def _normalize_rerank_score(score: float) -> float:
    """将 Reranker 的任意实数 logit 稳定映射到 [0, 1]。"""
    bounded = max(-60.0, min(60.0, score))
    return 1.0 / (1.0 + math.exp(-bounded))


def ensure_collection(
        milvus_client: MilvusClient,
        collection_name: str,
        dense_dim: int,
) -> None:
    """创建或校验与检索代码一致的 Milvus 集合，避免初始化脚本与运行时 Schema 漂移。"""
    if not milvus_client.has_collection(collection_name):
        schema = milvus_client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name='id', datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field(field_name='chunk_id', datatype=DataType.VARCHAR, max_length=96)
        schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=dense_dim)
        schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name='parent_id', datatype=DataType.VARCHAR, max_length=96)
        schema.add_field(field_name='parent_content', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='timestamp', datatype=DataType.VARCHAR, max_length=50)
        schema.add_field(field_name='tenant_id', datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name='document_key', datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name='document_id', datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name='source_location', datatype=DataType.VARCHAR, max_length=2048)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name='dense_vector', index_name='dense_index', index_type='HNSW',
            metric_type='IP', params={'M': 16, 'efConstruction': 128},
        )
        index_params.add_index(
            field_name='sparse_vector', index_name='sparse_index',
            index_type='SPARSE_INVERTED_INDEX', metric_type='IP',
            params={'drop_ratio_build': 0.2},
        )
        milvus_client.create_collection(
            collection_name, schema=schema, index_params=index_params,
        )
        logger.info(f'成功创建集合 [{collection_name}] 并建立索引')
    else:
        description = milvus_client.describe_collection(collection_name)
        existing_fields = {field['name'] for field in description.get('fields', [])}
        missing = sorted(_REQUIRED_FIELDS - existing_fields)
        if missing:
            raise RuntimeError(
                f'Milvus 集合 [{collection_name}] 使用旧 Schema，缺少字段: {missing}。'
                '请先备份并迁移/重建集合，避免混合读写不兼容的数据。'
            )
        logger.info(f'集合 [{collection_name}] 已存在，Schema 校验通过')

    milvus_client.load_collection(collection_name)


class VectorStore:
    """BGE-M3 混合检索与 BGE Reranker 精排。"""

    def __init__(
        self,
        collection_name: str | None = None,
        host: str | None = None,
        port: int | None = None,
        database: str | None = None,
    ):
        self.collection_name = collection_name or config.collection_name
        self.host = host or config.milvus_host
        self.port = port or config.milvus_port
        self.database = database or config.milvus_database_name

        logger.debug('正在加载 BGE-M3 Embedding 模型...')
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=config.bge_m3_model_path,
            use_f16=False,
            device='cpu',
        )
        self.dense_dim = self.embedding_function.dim['dense']

        logger.info('正在加载 BGE Reranker 模型...')
        self.reranker = BGERerankFunction(config.reranker_model_path, device='cpu')
        self.milvus_client = MilvusClient(uri=config.milvus_uri, db_name=self.database)
        self._create_or_load_collection()

    def _create_or_load_collection(self) -> None:
        ensure_collection(self.milvus_client, self.collection_name, self.dense_dim)

    def add_documents(
        self,
        documents: list[Document],
        batch_size: int = 32,
        tenant_id: str | None = None,
        replace_existing: bool = True,
    ) -> None:
        """写入文档块；新版本全部写入成功后清理该租户下的旧版本块。"""
        if not documents:
            logger.warning('传入的文档列表为空，跳过写入')
            return
        if batch_size < 1:
            raise ValueError('batch_size 必须大于 0')
        tenant = (tenant_id or config.default_tenant_id).strip()
        if not tenant:
            raise ValueError('tenant_id 不能为空')

        versions_by_key: dict[str, str] = {}
        if replace_existing:
            for doc in documents:
                document_key = str(doc.metadata.get('document_key') or '')
                document_id = str(doc.metadata.get('document_id') or '')
                if not document_key:
                    continue
                previous_version = versions_by_key.setdefault(document_key, document_id)
                if previous_version != document_id:
                    raise ValueError(f'同一次写入包含文件 [{document_key}] 的多个内容版本')

        total = len(documents)
        for start in range(0, total, batch_size):
            batch_docs = documents[start:start + batch_size]
            embeddings = self.embedding_function([doc.page_content for doc in batch_docs])
            data = []
            for index, doc in enumerate(batch_docs):
                chunk_id = str(doc.metadata['id'])
                data.append({
                    'id': _storage_id(tenant, chunk_id),
                    'chunk_id': chunk_id,
                    'text': doc.page_content,
                    'dense_vector': embeddings['dense'][index],
                    'sparse_vector': _parse_sparse_row(embeddings['sparse'], index),
                    'parent_id': doc.metadata.get('parent_id', ''),
                    'parent_content': doc.metadata.get('parent_content', doc.page_content),
                    'timestamp': doc.metadata.get('timestamp', 'unknown'),
                    'tenant_id': tenant,
                    'document_key': doc.metadata.get('document_key', ''),
                    'document_id': doc.metadata.get('document_id', ''),
                    'source_location': doc.metadata.get('source_location', ''),
                })
            self.milvus_client.upsert(collection_name=self.collection_name, data=data)

        # 新版本全部写入成功后再清理旧版本，避免向量化或写入失败造成知识丢失。
        for document_key, current_version in versions_by_key.items():
            filter_expression = (
                f'tenant_id == "{_escape_filter_string(tenant)}" and '
                f'document_key == "{_escape_filter_string(document_key)}" and '
                f'document_id != "{_escape_filter_string(current_version)}"'
            )
            self.milvus_client.delete(collection_name=self.collection_name, filter=filter_expression)

        logger.info(f'全部文档写入完成，租户 [{tenant}]，共计 {total} 条')

    def hybrid_search_with_rerank(
        self,
        query: str,
        tenant_id: str,
        k: int | None = None,
        top_n: int | None = None,
    ) -> list[Document]:
        """仅在指定租户内执行双路召回和精排。"""
        if not query or not query.strip() or not tenant_id.strip():
            return []
        k = k or config.retrieval_k
        top_n = top_n or config.candidate_m
        tenant_filter = f'tenant_id == "{_escape_filter_string(tenant_id)}"'

        query_embeddings = self.embedding_function([query])
        dense_request = AnnSearchRequest(
            data=[query_embeddings['dense'][0]], anns_field='dense_vector',
            param={'metric_type': 'IP', 'params': {'ef': 64}},
            limit=k, expr=tenant_filter,
        )
        sparse_request = AnnSearchRequest(
            data=[_parse_sparse_row(query_embeddings['sparse'], 0)], anns_field='sparse_vector',
            param={'metric_type': 'IP', 'params': {'drop_ratio_search': 0.2}},
            limit=k, expr=tenant_filter,
        )
        search_results = self.milvus_client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=WeightedRanker(0.7, 0.3),
            limit=k,
            output_fields=[
                'text', 'parent_id', 'parent_content', 'timestamp',
                'document_id', 'document_key', 'source_location',
            ],
        )
        if not search_results or not search_results[0]:
            return []

        child_chunks = [_doc_from_hit(hit['entity']) for hit in search_results[0]]
        parent_docs = _get_unique_parent_docs(child_chunks)
        if not parent_docs:
            return []

        rerank_results = self.reranker(
            query=query,
            documents=[doc.page_content for doc in parent_docs],
            top_k=min(top_n, len(parent_docs)),
        )
        ranked_documents = []
        for result in rerank_results:
            document = parent_docs[result.index]
            raw_score = float(result.score)
            document.metadata['rerank_score_raw'] = raw_score
            document.metadata['rerank_score'] = _normalize_rerank_score(raw_score)
            ranked_documents.append(document)
        return ranked_documents
