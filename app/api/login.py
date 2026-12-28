"""
login - 登录鉴权

Author: alex august
Version: 0.0.1
"""
import hashlib
from datetime import UTC, datetime

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import config
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_access_token,
    verify_password,
)
from app.dependencies import (
    get_current_user,
    get_db_session,
    get_redis_client,
    security_scheme,
)

router = APIRouter(prefix='/api', tags=['用户管理'])


class UserLoginInfo(BaseModel):
    """登录只校验输入边界；密码强度规则属于注册和修改密码流程。"""
    username: str = Field(pattern=r'^\w{4,20}$')
    password: str = Field(min_length=1, max_length=128)


class UserTokenResponse(BaseModel):
    """用户令牌信息（登录成功的数据结构）"""
    access_token: str
    token_type: str = 'bearer'


async def _enforce_rate_limit(
        redis_cli: Redis,
        request: Request,
        scope: str,
        subject: str,
        max_attempts: int,
        window_seconds: int,
) -> str:
    """按客户端和主体限制尝试次数，返回成功登录后可清理的计数键。"""
    client_host = request.client.host if request.client else 'unknown'
    digest = hashlib.sha256(
        f'{scope}:{client_host}:{subject}'.encode('utf-8')
    ).hexdigest()
    key = f'{config.redis_key_prefix}:rate_limit:{scope}:{digest}'
    async with redis_cli.pipeline(transaction=True) as pipe:
        pipe.incr(key)
        # NX 保证只在首次尝试时设置过期时间，避免失败请求不断延长封禁窗口。
        pipe.expire(key, window_seconds, nx=True)
        attempts, _ = await pipe.execute()
    if attempts > max_attempts:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail='尝试次数过多，请稍后再试',
            headers={'Retry-After': str(window_seconds)},
        )
    return key


async def _rotate_refresh_token(
        redis_cli: Redis,
        current_key: str,
        new_key: str,
        user_id: str,
        expire_seconds: int,
) -> None:
    """以原子操作作废旧 Refresh Token 并写入新令牌，阻止并发重放。"""
    script = '''
    if redis.call('GET', KEYS[1]) ~= ARGV[1] then
        return 0
    end
    redis.call('DEL', KEYS[1])
    redis.call('SET', KEYS[2], ARGV[1], 'EX', ARGV[2])
    return 1
    '''
    rotated = await redis_cli.eval(
        script,
        2,
        current_key,
        new_key,
        user_id,
        expire_seconds,
    )
    if rotated != 1:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Refresh Token 已使用或已失效',
        )


def _set_refresh_cookie(response: Response, refresh_token: str) -> None:
    response.set_cookie(
        # cookie 是以键值对形式保存的
        key=config.refresh_token_cookie_name,
        value=refresh_token,
        # cookie 是具备有效期的，如果过期 cookie 信息就自动失效
        max_age=config.jwt_refresh_token_expire_days * 24 * 60 * 60,
        httponly=True,
        secure=config.refresh_token_cookie_secure,
        samesite=config.refresh_token_cookie_samesite,
        path=config.refresh_token_cookie_path,
        domain=config.refresh_token_cookie_domain,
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
        request: Request,
        db_session: AsyncSession = Depends(get_db_session),  # 显式注入数据库会话
        redis_cli: Redis = Depends(get_redis_client)         # 显式注入Redis连接
):
    login_attempt_key = await _enforce_rate_limit(
        redis_cli,
        request,
        'login',
        user.username.lower(),
        config.login_rate_limit_attempts,
        config.login_rate_limit_window_seconds,
    )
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
        f'{config.redis_key_prefix}:refresh_token:{refresh_token}',
        user_id,
        ex=config.jwt_refresh_token_expire_days * 24 * 60 * 60
    )

    # 登录成功后清除当前客户端与用户的失败计数。
    await redis_cli.delete(login_attempt_key)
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
        request: Request,
        refresh_token: str | None = Cookie(
            default=None,
            alias=config.refresh_token_cookie_name,
        ),
        db_session: AsyncSession = Depends(get_db_session),
        redis_cli: Redis = Depends(get_redis_client)
):
    await _enforce_rate_limit(
        redis_cli,
        request,
        'refresh',
        refresh_token or 'missing',
        config.refresh_rate_limit_attempts,
        config.refresh_rate_limit_window_seconds,
    )
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='缺少 Refresh Token'
        )

    current_key = f'{config.redis_key_prefix}:refresh_token:{refresh_token}'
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

    # 重新签发 Access Token 和 Refresh Token；旧令牌核对、删除和新令牌写入必须原子完成。
    new_access_token = create_access_token(payload)
    new_refresh_token = create_refresh_token()
    new_key = f'{config.redis_key_prefix}:refresh_token:{new_refresh_token}'
    await _rotate_refresh_token(
        redis_cli,
        current_key,
        new_key,
        user_id,
        config.jwt_refresh_token_expire_days * 24 * 60 * 60,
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
            alias=config.refresh_token_cookie_name,
        ),
        bearer: HTTPAuthorizationCredentials = Depends(security_scheme),
        redis_cli: Redis = Depends(get_redis_client)
):
    access_token = bearer.credentials

    if refresh_token:
        await redis_cli.delete(f'{config.redis_key_prefix}:refresh_token:{refresh_token}')

    payload = decode_access_token(access_token)
    if payload:
        exp_timestamp = payload.get('exp', 0)
        if exp_timestamp:
            now_timestamp = datetime.now(UTC).timestamp()
            ttl = int(exp_timestamp - now_timestamp)
            if ttl > 0:
                await redis_cli.set(
                    f'{config.redis_key_prefix}:blacklist:{access_token}',
                    'revoked',
                    ex=ttl
                )

    response.delete_cookie(
        key=config.refresh_token_cookie_name,
        path=config.refresh_token_cookie_path,
        domain=config.refresh_token_cookie_domain,
        secure=config.refresh_token_cookie_secure,
        httponly=True,
        samesite=config.refresh_token_cookie_samesite,
    )
    return {'message': '已成功登出'}
