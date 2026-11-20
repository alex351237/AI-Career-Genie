"""
login - 登录鉴权

Author: alex
Version: 0.0.1
"""
import re
from datetime import UTC, datetime

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, field_validator
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import settings
from backend.core.security import (
    create_access_token,
    create_refresh_token,
    decode_access_token,
    verify_password,
)
from backend.dependencies import (
    get_current_user,
    get_db_session,
    get_redis_client,
    security_scheme,
)

router = APIRouter(prefix='/api', tags=['用户管理'])


class UserLoginInfo(BaseModel):
    """登录信息（登录请求的数据结构）"""
    username: str
    password: str

    @field_validator('username')
    @classmethod
    def validate_username(cls, value):
        if not re.fullmatch(r'\w{4,20}', value):
            raise ValueError('无效的用户名')
        return value

    @field_validator('password')
    @classmethod
    def validate_strong_password(cls, value: str) -> str:
        if not re.search(r'[A-Z]', value):
            raise ValueError('密码必须包含至少一个大写字母')
        if not re.search(r'[a-z]', value):
            raise ValueError('密码必须包含至少一个小写字母')
        if not re.search(r'\d', value):
            raise ValueError('密码必须包含至少一个数字')
        if not re.search(r'[@$!%*?&]', value):
            raise ValueError('密码必须包含至少一个特殊字符 (@$!%*?&)')
        return value


class UserTokenResponse(BaseModel):
    """用户令牌信息（登录成功的数据结构）"""
    access_token: str
    token_type: str = 'bearer'


def _set_refresh_cookie(response: Response, refresh_token: str) -> None:
    response.set_cookie(
        # cookie 是以键值对形式保存的
        key=settings.refresh_token_cookie_name,
        value=refresh_token,
        # cookie 是具备有效期的，如果过期 cookie 信息就自动失效
        max_age=settings.jwt_refresh_token_expire_days * 24 * 60 * 60,
        httponly=True,
        secure=settings.refresh_token_cookie_secure,
        samesite=settings.refresh_token_cookie_samesite,
        path=settings.refresh_token_cookie_path,
        domain=settings.refresh_token_cookie_domain,
    )


# 用户登录的过程：
# ① 接入 PostgreSQL，通过用户名查询用户信息，如果没有查到对应的用户信息直接 401
# ② 如果用户 is_active 是 False，直接 403；否则就进入密码校验环节，校验失败直接 401
# ③ 验证成功之后构造 JWT 载荷（不能放敏感信息），给用户签发 Access Token 和 Refresh Token
# ④ Refresh Token 缓存在 Redis 中，可以用来获得用户 ID（将来可以给 Access Token 续命）
# ⑤ Refresh Token 还需要通过 Response 写入浏览器缓存文件（Cookie）
# ⑥ 向用户返回签发的 JWT（Access token）
@router.post('/login', response_model=UserTokenResponse)
async def login(
        user: UserLoginInfo,  # 注入用户登录信息（用户名和密码）
        response: Response,   # 注入 HTTP 响应对象（向浏览器写入 cookie 信息）
        db_session: AsyncSession = Depends(get_db_session),  # 显式注入数据库会话
        redis_cli: Redis = Depends(get_redis_client)         # 显式注入Redis连接
):
    result = await db_session.execute(
        text(
            'SELECT id '
            '     , password_hash'
            '     , role '
            '     , tenant_id '
            '     , is_active '
            '  FROM users '
            ' WHERE username = :username'
            ' LIMIT 1'
        ),
        {'username': user.username},
    )
    row = result.fetchone()

    if not row:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='用户名或密码错误')
    if not row.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='账号已被禁用，请联系管理员')

    success = await verify_password(user.password, row.password_hash)
    if not success:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='用户名或密码错误')

    user_id = str(row.id)  # 将 UUID 转换成字符串
    payload = {'user_id': user_id, 'role': row.role, 'tenant_id': row.tenant_id}
    access_token = create_access_token(payload)
    refresh_token = create_refresh_token()

    # 将 Refresh Token（刷新令牌）和用户 ID 绑定保存到 Redis 缓存中
    # 意义：将来通过刷新令牌可以获得用户 ID，并通过用户 ID 为 JWT （访问令牌）续命
    await redis_cli.set(
        f'{settings.redis_key_prefix}:refresh_token:{refresh_token}',
        user_id,
        ex=settings.jwt_refresh_token_expire_days * 24 * 60 * 60
    )

    # 将刷新令牌通过浏览器 cookie 进行保存（通过 HTTP 响应对象改写浏览器 cookie）
    _set_refresh_cookie(response, refresh_token)
    return UserTokenResponse(access_token=access_token)


@router.get('/me')
async def get_me(current_user: dict = Depends(get_current_user)):
    return current_user


# Access Token 续命流程：
# ① 从 Cookie 中获取 Refresh Token，通过 Refresh Token 从 Redis 中获取对应的用户 ID
# ② 如果拿到了用户 ID，从 Postgresql 数据库中根据用户 ID 查询用户当前信息
# ③ 获取到用户信息以后重新构造 JWT 的载荷部分，删除掉原来的 Token，重新签发
# ④ 签发成功之后，JWT 通过 Response 返回，Refresh Token 写入 Redis 和浏览器 Cookie
@router.post('/refresh', response_model=UserTokenResponse)
async def refresh(
        response: Response,
        refresh_token: str | None = Cookie(
            default=None,
            alias=settings.refresh_token_cookie_name,
        ),
        db_session: AsyncSession = Depends(get_db_session),
        redis_cli: Redis = Depends(get_redis_client)
):
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='缺少 Refresh Token'
        )

    current_key = f'{settings.redis_key_prefix}:refresh_token:{refresh_token}'
    user_id = await redis_cli.get(current_key)
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='无效或已过期的 Refresh Token'
        )

    result = await db_session.execute(
        text(
            'SELECT role '
            '     , tenant_id '
            '     , is_active '
            '  FROM users '
            ' WHERE id = :user_id'
        ),
        {'user_id': user_id},
    )
    row = result.fetchone()

    if not row:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='用户名不存在')

    if not row.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='账号已被禁用，请联系管理员')

    payload = {'user_id': user_id, 'role': row.role, 'tenant_id': row.tenant_id}

    await redis_cli.delete(current_key)

    # 重新签发 Access Token 和 Refresh Token
    new_access_token = create_access_token(payload)
    new_refresh_token = create_refresh_token()

    # Refresh Token 写入 Redis（将 Refresh Token 和用户 ID 关联，给 Access Token 续命）
    await redis_cli.set(
        f'{settings.redis_key_prefix}:refresh_token:{new_refresh_token}',
        user_id,
        ex=settings.jwt_refresh_token_expire_days * 24 * 60 * 60
    )
    # Refresh Token 写入浏览器 Cookie（续命和注销都要用到 Refresh Token）
    _set_refresh_cookie(response, new_refresh_token)

    # 通过响应签发 JWT（Access Token ---> 下次访问填入请求头 Authorization）
    return UserTokenResponse(access_token=new_access_token)


@router.post('/logout')
async def logout(
        response: Response,
        refresh_token: str | None = Cookie(
            default=None,
            alias=settings.refresh_token_cookie_name,
        ),
        bearer: HTTPAuthorizationCredentials = Depends(security_scheme),
        redis_cli: Redis = Depends(get_redis_client)
):
    access_token = bearer.credentials

    if refresh_token:
        await redis_cli.delete(f'{settings.redis_key_prefix}:refresh_token:{refresh_token}')

    payload = decode_access_token(access_token)
    if payload:
        exp_timestamp = payload.get('exp', 0)
        if exp_timestamp:
            now_timestamp = datetime.now(UTC).timestamp()
            ttl = int(exp_timestamp - now_timestamp)
            if ttl > 0:
                await redis_cli.set(
                    f'{settings.redis_key_prefix}:blacklist:{access_token}',
                    'revoked',
                    ex=ttl
                )

    response.delete_cookie(
        key=settings.refresh_token_cookie_name,
        path=settings.refresh_token_cookie_path,
        domain=settings.refresh_token_cookie_domain,
        secure=settings.refresh_token_cookie_secure,
        httponly=True,
        samesite=settings.refresh_token_cookie_samesite,
    )
    return {'message': '已成功登出'}
