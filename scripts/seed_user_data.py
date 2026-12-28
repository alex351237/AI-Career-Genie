"""
seed_data - 添加用户测试数据

Author: alex august
Version: 0.0.1
"""
import uuid6
from pwdlib import PasswordHash
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import config
from app.core.logger import logger, setup_logger

SQL_INSERT_STMT = text(
    '''
    INSERT INTO users 
        (id, tenant_id, username, email, password_hash, role)
    VALUES 
        (:id, :tenant_id, :username, :email, :password_hash, :role)
    ON CONFLICT DO NOTHING
    '''
)


async def seed_users():
    """在开发或测试环境灌入 5 个测试账号。"""
    if config.app_env == 'production':
        raise RuntimeError('禁止在生产环境写入固定密码的测试账号')

    hasher = PasswordHash.recommended()
    engine = create_async_engine(config.database_uri)
    async_session_factory = async_sessionmaker(engine)

    logger.info('✅ 数据库连接成功，开始灌入测试账号')
    try:
        users = [
            {'username': 'admin', 'email': 'admin@eduagent.local', 'pwd': 'Admin@123456', 'role': 'admin'},
            {'username': 'teacher01', 'email': 'teacher01@eduagent.local', 'pwd': 'Teacher@123456', 'role': 'teacher'},
            {'username': 'teacher02', 'email': 'teacher02@eduagent.local', 'pwd': 'Teacher@123456', 'role': 'teacher'},
            {'username': 'student01', 'email': 'student01@eduagent.local', 'pwd': 'Student@123456', 'role': 'student'},
            {'username': 'student02', 'email': 'student02@eduagent.local', 'pwd': 'Student@123456', 'role': 'student'},
        ]
        async with async_session_factory() as session:
            async with session.begin():
                for user in users:
                    await session.execute(SQL_INSERT_STMT, {
                        'id': str(uuid6.uuid7()),
                        'tenant_id': 'tenant_default',
                        'username': user['username'],
                        'email': user['email'],
                        'password_hash': hasher.hash(user['pwd']),
                        'role': user['role'],
                    })
            logger.info('✅ 测试账号灌入完成！！！')
    finally:
        await engine.dispose()


if __name__ == '__main__':
    import asyncio

    setup_logger(console_level='DEBUG')
    asyncio.run(seed_users())
