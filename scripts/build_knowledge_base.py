"""
build_knowledge_base - 从文档目录构建 Milvus 知识库

Author: alex august
Version: 0.0.1
"""
import argparse
import asyncio

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.config import config as settings
from app.core.llm.config import AgentType
from app.core.llm.factory import get_llm
from app.core.logger import logger, setup_logger
from app.services.document_processor import load_documents_from_directory, split_documents
from app.services.vector_store import VectorStore

CONTEXTUAL_CHUNK_PROMPT = '''
你是一个技术文档索引器，负责为 RAG 生成文档片段的上下文描述。

【整个文档】
<document>{document_text}</document>

【文档片段】
<chunk>{chunk_content}</chunk>

【任务】
用 1-3 句话描述该片段的上下文信息，帮助检索时更好的理解其语义。

【要求】
1. 说明片段在文档中的位置和作用（如“开篇介绍”、“核心原理部分”、“代码示例部分”、“注意事项”等）。
2. 提取片段涉及的关键技术术语和实体（如框架名、组件名、API、配置项等）。
3. 如果片段依赖上下文才能理解（如代词“它”、“该方法”等），明确指代对象。
4. 不要复述片段原文，只补充片段之外的上下文信息。
5. 只输出描述文本，不要加前缀、标签或 Markdown 格式。
'''


async def generate_chunk_context(
        llm,
        document_text: str,
        chunk_content: str,
        semaphore: asyncio.Semaphore,
) -> str:
    """用大模型为文档片段生成一句定位描述"""
    async with semaphore:
        try:
            prompt = ChatPromptTemplate.from_template(CONTEXTUAL_CHUNK_PROMPT)
            chain = prompt | llm | StrOutputParser()
            return await chain.ainvoke({
                'document_text': document_text,
                'chunk_content': chunk_content,
            })
        except Exception as e:
            logger.warning(f'上下文生成失败，保留原始 chunk：{e}')
            return ''


async def add_context(
        chunks: list[Document],
        docs: list[Document],
        concurrency: int | None = None,
) -> list[Document]:
    """Contextual RAG：为 chunk 生成上下文描述，拼接到 chunk 文本前方。"""
    full_doc_text = '\n\n'.join(d.page_content for d in docs)[:8000]
    llm = get_llm(AgentType.GENERAL)
    semaphore = asyncio.Semaphore(concurrency or settings.max_contextual_rag_tasks)

    coros = [
        generate_chunk_context(llm, full_doc_text, chunk.page_content, semaphore)
        for chunk in chunks
    ]
    contexts = await asyncio.gather(*coros, return_exceptions=True)

    enriched = 0
    for chunk, ctx in zip(chunks, contexts):
        if isinstance(ctx, Exception) or not ctx:
            continue
        chunk.page_content = f'{ctx}\n\n{chunk.page_content}'
        enriched += 1

    logger.debug(f'上下文增强完成: {enriched} 块已添加描述')
    return chunks


async def build_pipeline(
        directory_path: str,
        tenant_id: str = settings.default_tenant_id,
        use_context: bool = False,
) -> int:
    """知识库建库流水线：文档加载 → 文档切割 → Contextual RAG → BGE-M3 嵌入 → 写入 Milvus。"""
    print(f'\n{"=" * 52}')
    print('AI Career Genie 知识库构建')
    print(f' 文档目录  ：{directory_path}')
    print(f' 租户      ：{tenant_id}')
    print(f' Contextual RAG：{"启用" if use_context else "跳过"}')
    print(f'{"=" * 52}\n')

    docs = await asyncio.to_thread(load_documents_from_directory, directory_path)
    if not docs:
        logger.warning(f'目录中没有可加载的文档: {directory_path}')
        return 0

    chunks = await asyncio.to_thread(split_documents, docs)
    logger.info(f'文档加载与切割完成: {len(docs)} 页/段 → {len(chunks)} 个子块')

    if use_context and chunks:
        chunks = await add_context(chunks, docs)

    store = await asyncio.to_thread(VectorStore)
    await asyncio.to_thread(store.add_documents, chunks, 32, tenant_id, True)
    logger.info(f'写入 Milvus 完成: {len(chunks)} 个子块，租户 {tenant_id}')
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description='构建求职知识库向量索引')
    parser.add_argument('directory', help='包含 PDF / Markdown / Word / 图片等文档的目录')
    parser.add_argument('--tenant', default=settings.default_tenant_id, help='租户 ID')
    parser.add_argument('--use-context', action='store_true', help='启用 Contextual RAG 上下文增强')
    args = parser.parse_args()

    setup_logger(console_level='DEBUG')
    asyncio.run(build_pipeline(args.directory, tenant_id=args.tenant, use_context=args.use_context))


if __name__ == '__main__':
    main()
