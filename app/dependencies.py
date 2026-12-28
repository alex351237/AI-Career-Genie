"""
dependencies - 依赖注入

经验：长会话，短事务！！！（会话可以保留很长时间，但事务一定要尽快提交！！！）
说明：如果事务放在整个路由函数，事务有可能长时间不提交或回滚，严重影响数据库性能。

Author: alex august
Date    :2026/11/27
describe:
"""
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncGenerator
from uuid import UUID

import redis.asyncio as aioredis
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import config
from app.core.logger import logger

if TYPE_CHECKING:
    from pymilvus import AsyncMilvusClient

# 创建异步引擎对象（支持数据库连接池操作）
engine = create_async_engine(
    config.database_uri,
    pool_size=16,
    max_overflow=16,
    pool_timeout=30,
    pool_pre_ping=True,
    pool_recycle=1800,
    echo=False,
)
# 创建一个会话工厂对象
async_session_factory = async_sessionmaker(engine, expire_on_commit=False)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """获取数据库会话"""
    async with async_session_factory() as session:
        yield session


# Redis 连接池（惰性连接：创建对象时不会真正建立连接）
redis_client = aioredis.from_url(
    url=config.redis_uri,
    password=config.redis_password,
    decode_responses=True,
)


def get_redis_client() -> Redis:
    """获取 Redis 客户端"""
    return redis_client


_milvus_client: "AsyncMilvusClient | None" = None


def get_milvus_client() -> "AsyncMilvusClient":
    """获取 Milvus 异步客户端（进程内单例；延迟导入，避免无向量库场景加载重依赖）"""
    global _milvus_client
    client = _milvus_client
    if client is None:
        from pymilvus import AsyncMilvusClient

        client = AsyncMilvusClient(uri=config.milvus_uri)
        _milvus_client = client
    return client


async def close_milvus_client() -> None:
    """关闭 Milvus 客户端"""
    global _milvus_client
    if _milvus_client is not None:
        await _milvus_client.close()
        _milvus_client = None


@asynccontextmanager
async def lifespan(_app: Any) -> AsyncGenerator[None, None]:
    """应用生命周期：进程退出时释放连接资源"""
    try:
        yield
    finally:
        await redis_client.aclose()
        await engine.dispose()
        await close_milvus_client()
        logger.info('dependencies.shutdown | resources released')


# 通过该对象可以从 HTTP 请求头中获得 Authorization 字段对应的内容（Bearer 后面的部分）
security_scheme = HTTPBearer()


async def get_current_user(
        bearer: HTTPAuthorizationCredentials = Depends(security_scheme),
        redis_cli: Redis = Depends(get_redis_client),
) -> dict:
    """从请求头的 Authorization 中获取 JWT 并校验，返回用户载荷"""
    from app.core.security import decode_access_token

    # 通过 HTTPAuthorizationCredentials 对象的 credentials 属性获得 JWT（Access Token）
    access_token = bearer.credentials

    # 检查 Access Token 是否在黑名单中（用户退出登录后 JWT 立即失效）
    in_blacklist = await redis_cli.exists(f'{config.redis_key_prefix}:blacklist:{access_token}')
    if in_blacklist:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token 已失效（用户已登出）',
        )

    payload = decode_access_token(access_token)

    # 如果 JWT 解码不出载荷部分，那么它一定是无效的、过期的或伪造的
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='无效或过期的凭证',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    user_id = payload.get('user_id')
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='无效的凭证载荷',
        )
    try:
        user_uuid = UUID(str(user_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='无效的用户标识',
        ) from None

    # 每次鉴权读取用户当前状态，确保禁用/删除立即生效，并避免角色和租户长期滞留旧值。
    async with async_session_factory() as session:
        result = await session.execute(
            text(
                'SELECT username, role, tenant_id, is_active '
                'FROM users WHERE id = :user_id LIMIT 1'
            ),
            {'user_id': str(user_uuid)},
        )
        row = result.fetchone()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='用户不存在',
        )
    if not row.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail='账号已被禁用，请联系管理员',
        )

    payload.update({
        'user_id': str(user_uuid),
        'username': row.username,
        'role': row.role,
        'tenant_id': row.tenant_id,
    })
    return payload
