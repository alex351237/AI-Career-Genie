"""问答缓存与会话历史的异步 Redis 访问。"""

import hashlib
import json
from typing import Any

import redis.asyncio as redis

from app.config import config
from app.core.logger import logger
from app.dependencies import redis_client


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()[:24]


class RedisClient:
    """带租户隔离的异步缓存客户端。"""

    def __init__(
        self,
        default_ttl: int | None = None,
        key_prefix: str | None = None,
        tenant_id: str | None = None,
        client: redis.Redis | None = None,
    ):
        self.client = client or redis_client
        self.default_ttl = default_ttl if default_ttl is not None else config.qas_cache_ttl
        self.key_prefix = key_prefix or config.cache_key_prefix
        self.tenant_id = tenant_id or config.default_tenant_id

    @classmethod
    def for_qas(cls, tenant_id: str | None = None) -> 'RedisClient':
        return cls(config.qas_cache_ttl, config.cache_key_prefix, tenant_id)

    @classmethod
    def for_rag(cls, tenant_id: str | None = None) -> 'RedisClient':
        return cls(config.rag_cache_ttl, config.rag_cache_key_prefix, tenant_id)

    @staticmethod
    def _tenant_scope(tenant_id: str) -> str:
        if not tenant_id or not tenant_id.strip():
            raise ValueError('tenant_id 不能为空')
        return _digest(tenant_id.strip())

    def scoped_key(self, name: str, tenant_id: str | None = None) -> str:
        """生成当前业务前缀下的租户隔离键。"""
        scope = self._tenant_scope(tenant_id or self.tenant_id)
        return f'{self.key_prefix}:{scope}:{name}'

    def _generate_query_key(self, query: str, tenant_id: str | None = None) -> str:
        clean_query = ' '.join(query.strip().lower().split())
        return self.scoped_key(f'cache:{_digest(clean_query)}', tenant_id)

    def _generate_history_key(
        self,
        session_id: str,
        student_id: str = '',
        tenant_id: str | None = None,
    ) -> str:
        scope = self._tenant_scope(tenant_id or self.tenant_id)
        if not session_id.strip() or not student_id.strip():
            raise ValueError('session_id 和 student_id 不能为空')
        session_scope = _digest(f'{student_id.strip()}:{session_id.strip()}')
        return f'{config.history_key_prefix}:{scope}:{session_scope}'

    async def ping(self) -> bool:
        return bool(await self.client.ping())

    async def set_data(self, key: str, value: Any, ttl: int | None = None) -> bool:
        expire_time = ttl if ttl is not None else self.default_ttl
        try:
            serialized_val = json.dumps(value, ensure_ascii=False)
            await self.client.set(key, serialized_val, ex=expire_time)
            logger.debug(f'数据成功写入 Redis [Key: {key}], TTL: {expire_time}s')
            return True
        except (redis.RedisError, TypeError, ValueError) as e:
            logger.error(f'Redis 存储失败 [Key: {key}]: {e}', exc_info=True)
            return False

    async def get_data(self, key: str) -> Any:
        try:
            value = await self.client.get(key)
            if value is None:
                logger.debug(f'Redis 缓存未命中 [Key: {key}]')
                return None
            logger.debug(f'Redis 缓存命中 [Key: {key}]')
            return json.loads(value)
        except (redis.RedisError, json.JSONDecodeError, TypeError) as e:
            logger.error(f'Redis 读取/解包失败 [Key: {key}]: {e}', exc_info=True)
            return None

    async def set_answer(
        self,
        query: str,
        answer_data: Any,
        ttl: int | None = None,
        tenant_id: str | None = None,
    ) -> bool:
        key = self._generate_query_key(query, tenant_id)
        return await self.set_data(key, answer_data, ttl=ttl)

    async def get_answer(self, query: str, tenant_id: str | None = None) -> Any:
        key = self._generate_query_key(query, tenant_id)
        answer = await self.get_data(key)
        if answer is not None:
            logger.info(f'从 Redis 成功获取缓存 [Query: {query[:16]}...]')
        return answer

    async def clear_cache(self) -> int:
        """仅清理当前租户、当前业务前缀的答案缓存。"""
        pattern = self.scoped_key('cache:*')
        deleted = 0
        batch: list[str] = []
        try:
            async for key in self.client.scan_iter(match=pattern, count=500):
                batch.append(key)
                if len(batch) >= 500:
                    deleted += await self.client.delete(*batch)
                    batch.clear()
            if batch:
                deleted += await self.client.delete(*batch)
            logger.info(f'已清理业务缓存 [Pattern: {pattern}], 删除 {deleted} 个键')
        except redis.RedisError as e:
            logger.error(f'清理业务缓存失败 [Pattern: {pattern}]: {e}', exc_info=True)
        return deleted

    async def add_chat_history(
        self,
        session_id: str,
        role: str,
        content: str,
        student_id: str = '',
        tenant_id: str | None = None,
    ) -> bool:
        key = self._generate_history_key(session_id, student_id, tenant_id)
        max_items = max(2, config.history_max_turns * 2)
        try:
            payload = json.dumps({'role': role, 'content': content}, ensure_ascii=False)
            pipe = self.client.pipeline()
            pipe.rpush(key, payload)
            pipe.ltrim(key, -max_items, -1)
            pipe.expire(key, config.qas_cache_ttl)
            await pipe.execute()
            return True
        except (redis.RedisError, TypeError, ValueError) as e:
            logger.error(f'会话记录写入失败 [Session: {session_id}]: {e}', exc_info=True)
            return False

    async def get_chat_history(
        self,
        session_id: str,
        student_id: str = '',
        tenant_id: str | None = None,
    ) -> list[dict[str, str]]:
        key = self._generate_history_key(session_id, student_id, tenant_id)
        try:
            raw_items = await self.client.lrange(key, 0, -1)
        except (redis.RedisError, ValueError) as e:
            logger.error(f'会话记录读取失败 [Session: {session_id}]: {e}', exc_info=True)
            return []

        messages: list[dict[str, str]] = []
        for raw in raw_items:
            try:
                item = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(item, dict) and 'role' in item and 'content' in item:
                messages.append({'role': str(item['role']), 'content': str(item['content'])})
        return messages

    async def clear_chat_history(
        self,
        session_id: str,
        student_id: str = '',
        tenant_id: str | None = None,
    ) -> int:
        key = self._generate_history_key(session_id, student_id, tenant_id)
        try:
            return int(await self.client.delete(key))
        except (redis.RedisError, ValueError) as e:
            logger.error(f'清空会话历史失败 [Session: {session_id}]: {e}', exc_info=True)
            return 0
