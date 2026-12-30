"""
verify_env - 项目环境配置自检工具

问：什么叫数据的完整性（integrity）?关系型数据库如何保证数据的完整性？
答：数据的完整性分为以下三种：
① 实体完整性 - 每条数据（记录）都是独一无二的，没有冗余数据 - 主键、唯一索引
② 引用完整性 - 从表的数据要参照主表 - 外键
③ 领域完整性 - 数据都是有效的，无效的数据无法录入 - 数据类型 / 数据长度 / 非空约束 / 默认值约束 / 检查约束

问：什么叫数据的一致性（consistency）?关系型数据库如何保证数据的一致性？
答：事务（transaction）- 锁机制 - 事务隔离级别（READ UNCOMMITTED / READ COMMITTED / REPEATABLE READ / SERIALIZABLE）
~ 如何查看当前会话的事务隔离级别
~ 如何修改当前会话的事务隔离级别

Author: alex august
Version: 0.0.1
"""
import logging

import redis.asyncio as aioredis
from pymilvus import AsyncMilvusClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import config as settings
from app.core.logger import logger, setup_logger


async def check_postgres():
    # 创建异步引擎对象（SQLAlchemy 库的要求）
    engine = create_async_engine(settings.database_uri)
    try:
        # 通过异步上下文获取数据库连接
        async with engine.connect() as conn:
            # 提醒：所有 SQL 语句必须通过 text 函数处理
            await conn.execute(text('SELECT 1'))
            logger.info('✅ PostgreSQL 连通')
    finally:
        await engine.dispose()


async def check_redis():
    # 提示：from_url 函数底层创建了 Redis 连接池，而且使用了（虚拟）代理模式
    redis_client = aioredis.from_url(
        url=settings.redis_uri,
        password=settings.redis_password,
        decode_responses=True
    )
    try:
        # 心跳事件
        result = await redis_client.ping()
        if result:
            logger.info('✅ Redis 连接成功')
    finally:
        await redis_client.aclose()


async def check_milvus():
    # 创建异步 Milvus 客户端对象
    async_client = AsyncMilvusClient(uri=settings.milvus_uri)
    try:
        await async_client.list_collections()
        logger.info('✅ Milvus 连通')
    except Exception as e:
        logger.error(f'❌ Milvus 连接失败：{e}', exc_info=True)
    finally:
        await async_client.close()


async def main():
    setup_logger(console_level=logging.DEBUG)

    await check_postgres()
    await check_redis()
    await check_milvus()


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
