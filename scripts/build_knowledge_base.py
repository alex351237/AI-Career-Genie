"""
build_knowledge_base - 导入知识库文档

Author: alex august
Version: 0.0.1
"""
import asyncio

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from backend.config import BASE_DIR, settings
from backend.core.document_loaders import load_document
from backend.core.document_splitters import split_documents
from backend.core.knowledge_base import DocumentChunk, KnowledgeBaseClient, embed_chunks
from backend.core.llm.config import AgentType
from backend.core.llm.factory import get_llm
from backend.core.logger import logger, setup_logger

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
        concurrency: int = settings.max_contextual_rag_tasks
) -> list[Document]:
    """
    Contextual RAG：为 chunk 生成上下文描述，拼接到 chunk 文本前方。
    拼接后格式：<上下文描述一句话>\\n\\n<原始 chunk 文本>
    """
    full_doc_text = '\n\n'.join(d.page_content for d in docs)[:8000]
    llm = get_llm(AgentType.GENERAL)

    # 通过 Semaphore（信号量）对象控制并发量
    semaphore = asyncio.Semaphore(concurrency)

    coros = [
        generate_chunk_context(llm, full_doc_text, chunk.page_content, semaphore)
        for chunk in chunks
    ]
    contexts = await asyncio.gather(*coros, return_exceptions=True)

    enriched = 0
    for chunk, ctx in zip(chunks, contexts):
        if isinstance(ctx, Exception):
            continue
        if ctx:
            chunk.page_content = f'{ctx}\n\n{chunk.page_content}'
            enriched += 1

    logger.debug(f'上下文增强完成: {enriched} 块已添加描述')
    return chunks


async def write_to_milvus(doc_chunks: list[DocumentChunk]):
    """
    将 DocumentChunk 列表写入 Milvus
    说明：先按 document_id 删除同文档旧版本 chunk，再批量 upsert，保证文档更新时不残留旧数据。
    """
    if not doc_chunks:
        return

    kb = KnowledgeBaseClient()
    document_id = doc_chunks[0].document_id

    logger.info(f'🗑️删除旧版本 chunk（{document_id=}）')
    await kb.delete_document_chunks(document_id)

    written = await kb.upsert_chunks(doc_chunks)
    logger.info(f'✅写入 {written=} 块完成')


async def build_pipeline(
        file_path: str,
        course_id: str,
        tenant_id: str = settings.default_tenant_id,
        version: str = '1.0',
        use_context: bool = False,
):
    """
    知识库建库完整流水线：文档加载 --> 文档切割 --> Contextual RAG --> BGE-M3 嵌入 --> 写入 Milvus
    """
    print(f'\n{'=' * 52}')
    print('EduAgent 知识库构建')
    print(f' 文件      ：{file_path}')
    print(f' 课程      ：{course_id}')
    print(f' 租户      ：{tenant_id}')
    print(f' Contextual RAG：{'启用' if use_context else '跳过'}')
    print(f'{'=' * 52}\n')

    # Step 1：文档加载
    print('Step 1/5 读取文档')
    docs = await asyncio.to_thread(load_document, file_path)

    # Step 2：文档切片
    print('\nStep 2/5 智能分块')
    chunks = await asyncio.to_thread(split_documents, docs, file_path)

    # Step 3：Contextual RAG
    if use_context and chunks:
        print('\nStep 3/5 Contextual RAG')
        chunks = await add_context(chunks, docs)

    # Step 4：BGE-M3 嵌入
    print('\nStep 4/5  BGE-M3 嵌入')
    doc_chunks = await asyncio.to_thread(
        embed_chunks,
        chunks,
        course_id=course_id,
        tenant_id=tenant_id,
        version=version,
    )

    # Step 5：写入
    print("\nStep 5/5  写入 Milvus")
    await write_to_milvus(doc_chunks)


def main():
    import uuid6
    setup_logger(console_level='DEBUG')
    asyncio.run(
        build_pipeline(
            file_path=str(BASE_DIR / 'data/异步编程指南.pdf'),
            course_id=str(uuid6.uuid7()),
            tenant_id='tenant_default',
            version='1.0',
            use_context=True,
        )
    )


if __name__ == '__main__':
    main()
