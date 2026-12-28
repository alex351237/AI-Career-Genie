"""
security - 密码哈希与 JWT 令牌

Author: alex august
Date    :2026/11/27
describe:
"""
import asyncio
import secrets
from datetime import datetime, timedelta, timezone
from functools import partial
from uuid import uuid4

import jwt
from pwdlib import PasswordHash

from app.config import config

hasher = PasswordHash.recommended()


# 提示：耗时间的操作一定要记得异步化处理！！！
async def verify_password(password: str, hash_digest: str) -> bool:
    """验证密码"""
    func = partial(hasher.verify, password=password, hash=hash_digest)
    return await asyncio.to_thread(func)


async def get_password_hash(password: str) -> str:
    """获取密码摘要（指纹）"""
    func = partial(hasher.hash, password=password)
    return await asyncio.to_thread(func)


def create_access_token(data: dict) -> str:
    """生成带必要声明和唯一标识的 Access Token。"""
    payload = data.copy()  # 将数据拷贝一份作为载荷（函数无副作用设计）
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=config.jwt_access_token_expire_minutes)
    payload.update({
        'exp': expire,
        'iat': now,
        'jti': uuid4().hex,
        'iss': config.jwt_issuer,
        'aud': config.jwt_audience,
        'type': 'access',
    })
    return jwt.encode(payload, config.jwt_secret_key, algorithm=config.jwt_algorithm)


def create_refresh_token() -> str:
    """生成 Refresh Token"""
    return secrets.token_urlsafe(32)


def decode_access_token(token: str) -> dict | None:
    """解码令牌"""
    try:
        payload = jwt.decode(
            token,
            config.jwt_secret_key,
            algorithms=[config.jwt_algorithm],
            issuer=config.jwt_issuer,
            audience=config.jwt_audience,
            require=['exp', 'iat', 'jti', 'iss', 'aud', 'type', 'user_id'],
        )
        if payload.get('type') != 'access':
            return None
        return payload
    except jwt.PyJWTError:
        return None
