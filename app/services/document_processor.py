"""
Author: alex august
Date    :2026/11/9 14:43
describe:
"""
import hashlib
import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownTextSplitter, RecursiveCharacterTextSplitter
from datetime import datetime
from app.config import config, BASE_DIR
from app.core.logger import setup_logger
from app.services.document_loader.thy_factory import DocumentLoaderFactory

logger = logging.getLogger(f'{BASE_DIR.name}.{__name__}')


def load_documents_from_directory(directory_path: str) -> list[Document]:
    """从指定文件夹递归加载多种类型文件并添加业务元数据（返回未切割的原始文档的列表）"""
    documents = []

    # 从目录名提取学科类别（如 "ai_data" -> "ai"）
    # source = os.path.basename(directory_path).replace("_data", "")

    # 遍历指定目录及其子目录
    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)

            # 判断文件扩展名是否在工厂类支持的类型中
            if not DocumentLoaderFactory.is_supported(file_path):
                logger.warning(f'不支持的文件类型，已跳过: {file_path}')
                continue

            try:
                # 统一通过工厂类实例化适配的 Loader
                loader = DocumentLoaderFactory.get_loader(file_path)
                loaded_docs = loader.load()

                # 添加相应的业务元数据
                current_time = datetime.now().isoformat()
                for doc in loaded_docs:
                    # doc.metadata['source'] = source
                    doc.metadata['file_path'] = file_path
                    doc.metadata['timestamp'] = current_time

                documents.extend(loaded_docs)
                logger.debug(f'成功加载文件 [{file}]: 包含 {len(loaded_docs)} 个片段')

            except Exception as e:
                logger.error(f'加载文件 {file_path} 失败: {e}', exc_info=True)

    return documents


def _generate_doc_hash(filepath: str, content: str) -> str:
    """基于规范化路径和完整正文生成内容版本 ID。"""
    normalized_path = str(Path(filepath).resolve())
    return hashlib.sha256(f'{normalized_path}\0{content}'.encode('utf-8')).hexdigest()[:20]


def _generate_document_key(filepath: str) -> str:
    """生成不随正文变化的文件键，用于更新时删除该文件的旧块。"""
    return hashlib.sha256(str(Path(filepath).resolve()).encode('utf-8')).hexdigest()[:20]


def process_documents(
        directory_path: str,
        parent_chunk_size: int = config.parent_chunk_size,
        child_chunk_size: int = config.child_chunk_size,
        parent_chunk_overlap: int = config.parent_chunk_overlap,
        child_chunk_overlap: int = config.child_chunk_overlap
) -> list[Document]:
    """从目录加载并切割文档（返回子文档列表）"""
    documents = load_documents_from_directory(directory_path)
    return split_documents(
        documents,
        parent_chunk_size=parent_chunk_size,
        child_chunk_size=child_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap,
        child_chunk_overlap=child_chunk_overlap,
    )


def split_documents(
        documents: list[Document],
        parent_chunk_size: int = config.parent_chunk_size,
        child_chunk_size: int = config.child_chunk_size,
        parent_chunk_overlap: int = config.parent_chunk_overlap,
        child_chunk_overlap: int = config.child_chunk_overlap,
) -> list[Document]:
    """对已加载的 Document 列表进行父块/子块切割并补全来源与版本元数据。"""
    logger.debug(f'加载的文档数量: {len(documents)}')

    if not documents:
        return []

    # 初始化父块和子块分词器（通用）
    splitter_params = {
        'separators': [
            '\n\n',             # 1. 强段落分割
            '\n',               # 2. 换行分割
            r'。|！|？',         # 3. 中文句末标点
            r'\.\s|\!\s|\?\s',  # 4. 英文句末标点（带空格）
            r'；|;\s',          # 5. 分号（次级停顿）
            r'，|,\s',          # 6. 逗号（弱停顿）
            ' ',                # 7. 空格
            '',                 # 8. 字符级硬切分（兜底）
        ],
        'keep_separator': 'end',
        'is_separator_regex': True,
    }

    # 初始化 Splitter 实例
    text_parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap,
        **splitter_params
    )
    text_child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
        **splitter_params
    )

    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap
    )
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap
    )

    # PDF 等 Loader 可能按页返回多个 Document；先按文件合并，确保全文哈希和块 ID 稳定。
    documents_by_file: dict[str, list[Document]] = {}
    for document in documents:
        file_path = str(document.metadata.get('file_path') or document.metadata.get('source') or 'unknown')
        documents_by_file.setdefault(file_path, []).append(document)

    all_chunks: list[Document] = []
    for file_path, file_documents in documents_by_file.items():
        file_extension = Path(file_path).suffix.lower()
        is_markdown = file_extension == '.md'
        parent_splitter = markdown_parent_splitter if is_markdown else text_parent_splitter
        child_splitter = markdown_child_splitter if is_markdown else text_child_splitter
        logger.debug(f'正在切分文档: {file_path} | 类型: {"Markdown" if is_markdown else "Standard"}')

        full_content = '\n\n'.join(doc.page_content for doc in file_documents if doc.page_content)
        if not full_content.strip():
            continue
        document_key = _generate_document_key(file_path)
        document_id = _generate_doc_hash(file_path, full_content)
        merged_document = Document(
            page_content=full_content,
            metadata={
                **file_documents[0].metadata,
                'file_path': file_path,
                'source_location': file_path,
                'document_key': document_key,
                'document_id': document_id,
            },
        )
        parent_chunks = parent_splitter.split_documents([merged_document])

        for parent_index, parent_chunk in enumerate(parent_chunks):
            parent_id = f'doc_{document_id}_parent_{parent_index}'
            parent_chunk.metadata.update({
                'parent_id': parent_id,
                'parent_content': parent_chunk.page_content,
                'document_key': document_key,
                'document_id': document_id,
                'source_location': file_path,
            })
            child_chunks = child_splitter.split_documents([parent_chunk])
            for child_index, sub_chunk in enumerate(child_chunks):
                sub_chunk.metadata.update({
                    'id': f'{parent_id}_child_{child_index}',
                    'document_key': document_key,
                    'document_id': document_id,
                    'source_location': file_path,
                })
                all_chunks.append(sub_chunk)

    logger.debug(f'切分完成: 原始文件 {len(documents_by_file)} 个 | 生成子块 {len(all_chunks)} 个')
    return all_chunks

