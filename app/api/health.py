"""外部依赖健康检查。"""

import asyncio
import inspect
import time
from collections.abc import Callable
from typing import Any, Literal

import redis
from fastapi import APIRouter, Request

from app.api.schema import ApiResponse, HealthData
from app.config import config
from app.core.logger import logger

router = APIRouter(tags=['health'])


async def _probe_postgresql() -> None:
    from app.modules.info_support.qa_db import PostgreSQLClient

    await PostgreSQLClient().ping()


def _probe_redis() -> None:
    client = redis.Redis(
        host=config.redis_host,
        port=config.redis_port,
        password=config.redis_password or None,
        db=config.redis_db,
        decode_responses=True,
        socket_connect_timeout=config.health_probe_timeout,
        socket_timeout=config.health_probe_timeout,
    )
    try:
        client.ping()
    finally:
        client.close()


def _probe_milvus() -> None:
    from pymilvus import MilvusClient

    client = MilvusClient(uri=config.milvus_uri, db_name=config.milvus_database_name)
    try:
        client.list_collections()
    finally:
        close = getattr(client, 'close', None)
        if callable(close):
            close()


async def _run_probe(name: str, probe: Callable[[], Any]) -> Literal['up', 'down']:
    try:
        if inspect.iscoroutinefunction(probe):
            await asyncio.wait_for(probe(), timeout=config.health_probe_timeout)
        else:
            await asyncio.wait_for(
                asyncio.to_thread(probe),
                timeout=config.health_probe_timeout,
            )
        return 'up'
    except Exception as e:
        logger.warning(f'依赖探测失败 [{name}]: {e}')
        return 'down'


@router.get('/health', response_model=ApiResponse[HealthData], summary='健康检查')
async def health(request: Request) -> ApiResponse[HealthData]:
    dependencies: dict[str, Literal['up', 'down']] = {}
    # 串行探测，避免依赖故障时放大连接压力。
    for name, probe in (
        ('postgresql', _probe_postgresql),
        ('redis', _probe_redis),
        ('milvus', _probe_milvus),
    ):
        dependencies[name] = await _run_probe(name, probe)

    status: Literal['up', 'degraded'] = (
        'up' if all(value == 'up' for value in dependencies.values()) else 'degraded'
    )
    start_time = getattr(request.app.state, 'start_time', None) or time.time()
    return ApiResponse(data=HealthData(
        status=status,
        version=config.app_version,
        uptime_seconds=round(time.time() - start_time, 2),
        dependencies=dependencies,
    ))
