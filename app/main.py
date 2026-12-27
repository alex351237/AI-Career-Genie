"""
Author  :Alex Aug
Date    :2026/11/12 10:47
describe:
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.exceptions import AppError, ErrorCode, register_exception_handlers
from app.api import health, login, resumes
from app.config import BASE_DIR, config
from app.core.llm.factory import LLMFactory
from app.core.logger import logger
from app.dependencies import lifespan as resources_lifespan

logger = logging.getLogger(f'{BASE_DIR.name}.{__name__}')


@asynccontextmanager
async def lifespan(app: FastAPI):
    """初始化应用状态，并在退出时释放数据库、Redis 和模型客户端资源。"""
    app.state.start_time = time.time()
    app.state.qa_system = None
    async with resources_lifespan(app):
        try:
            yield
        finally:
            await LLMFactory.close_clients()


app = FastAPI(
    title=config.app_name,
    version=config.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins,
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)

register_exception_handlers(app)

app.include_router(health.router, prefix='/api')
app.include_router(login.router)
app.include_router(resumes.router, prefix=config.api_prefix)

app.mount(
    '/static',
    StaticFiles(directory=str(config.static_dir), check_dir=False),
    name='static',
)


@app.get('/', include_in_schema=False)
def index() -> FileResponse:
    index_file = config.static_dir / 'index.html'
    if not index_file.exists():
        raise AppError(ErrorCode.NOT_FOUND, '前端页面尚未部署', 404)
    return FileResponse(index_file)
