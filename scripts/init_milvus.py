"""
init_milvus - 初始化向量数据库集合

Author: alex august
Version: 0.0.1
"""
import argparse
import asyncio

from pymilvus import AsyncMilvusClient

from app.config import config as settings
from app.core.logger import logger, setup_logger
from app.services.vector_store import ensure_collection


async def main(recreate: bool = False) -> None:
    setup_logger(console_level='DEBUG')

    client = AsyncMilvusClient(uri=settings.milvus_uri, db_name=settings.milvus_database_name)
    try:
        if recreate and await client.has_collection(settings.collection_name):
            logger.warning(f'删除集合 {settings.collection_name}（原有向量数据将被清空）')
            await client.drop_collection(settings.collection_name)

        # 使用与 VectorStore 完全一致的 Schema，避免初始化与运行时字段不兼容。
        # ensure_collection 为同步 MilvusClient 接口，放到线程池执行避免阻塞事件循环。
        from pymilvus import MilvusClient

        sync_client = MilvusClient(uri=settings.milvus_uri, db_name=settings.milvus_database_name)
        try:
            await asyncio.to_thread(
                ensure_collection,
                sync_client,
                settings.collection_name,
                settings.bge_embedding_dim,
            )
        finally:
            sync_client.close()

        logger.info(f'当前集合: {await client.list_collections()}')
        if recreate:
            logger.warning('集合已重建，原有数据已清空，请重新运行 build_knowledge_base.py 导入数据')
    finally:
        await client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='初始化或校验 Milvus 知识库集合')
    parser.add_argument(
        '--recreate',
        action='store_true',
        help='删除并重建集合（会清空已有向量数据，请提前备份）',
    )
    args = parser.parse_args()
    asyncio.run(main(recreate=args.recreate))
