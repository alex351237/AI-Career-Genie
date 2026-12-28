"""
Author: alex august
Date    :2026/11/3 19:57
describe:
"""
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine.url import URL

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """项目核心配置"""

    # 应用与 HTTP 接口
    app_name: str = 'AI Career Genie'
    app_version: str = '0.1.0'
    app_env: Literal['development', 'test', 'production'] = 'development'
    api_prefix: str = '/api'
    cors_origins: list[str] = ['http://localhost:8000', 'http://127.0.0.1:8000']
    static_dir: Path = BASE_DIR / 'app' / 'frontend'

    # PostgreSQL 相关配置
    db_host:     str = 'localhost'
    db_port:     int = 5433
    db_name:     str = 'eduagent'
    db_user:     str = Field(..., validation_alias='DB_USER')
    db_password: str = Field(..., validation_alias='DB_PASSWORD')

    @property
    def database_uri(self) -> URL:
        return URL.create(
            drivername='postgresql+asyncpg',
            host=self.db_host,
            port=self.db_port,
            username=self.db_user,
            password=self.db_password,
            database=self.db_name,
        )

    # Redis 相关配置
    redis_host:       str = 'localhost'
    redis_port:       int = 6379
    redis_password:   str = Field(..., validation_alias='REDIS_PASSWORD')
    redis_db:         int = 0
    redis_key_prefix: str = 'eduagent'
    cache_key_prefix: str = 'eduagent:qas'
    rag_cache_key_prefix: str = 'eduagent:rag'
    history_key_prefix: str = 'eduagent:qa_history'
    qas_cache_ttl: int = Field(default=3600, gt=0)
    rag_cache_ttl: int = Field(default=1800, gt=0)
    history_max_turns: int = Field(default=10, ge=1)

    @property
    def redis_uri(self) -> str:
        return f'redis://{self.redis_host}:{self.redis_port}/{self.redis_db}'

    # Milvus 相关配置
    milvus_host:          str = 'localhost'
    milvus_port:          int = 19531
    milvus_database_name: str = 'default'
    bge_embedding_dim:    int = 1024
    collection_name:      str = 'knowledge_domain'
    models_dir:           Path = BASE_DIR / 'models'


    @property
    def milvus_uri(self) -> str:
        # noinspection HttpUrlsUsage
        return f'http://{self.milvus_host}:{self.milvus_port}'

    # LLM 相关配置
    deepseek_api_key:        str = Field(..., validation_alias='DEEPSEEK_API_KEY')
    deepseek_base_url:       str = 'https://api.deepseek.com'
    deepseek_model_chat:     str = 'deepseek-flash'
    deepseek_model_reasoner: str = 'deepseek-v4-pro'

    openai_api_key:        str = Field(..., validation_alias='OPENAI_API_KEY')
    openai_base_url:       str = 'https://twapi.openai-hk.com/v1'
    openai_model_chat:     str = 'gpt-6-luna'
    openai_model_reasoner: str = 'gpt-6-sol'

    # 模型路径配置
    bge_m3_model_path:     str = str(BASE_DIR / 'models/BAAI/bge-m3')
    reranker_model_path:   str = str(BASE_DIR / 'models/BAAI/bge-reranker-v2-m3')
    classifier_model_path: str = str(BASE_DIR / 'models/classifier/query-classifier-finetuned')

    # JWT（身份验证） 相关配置
    jwt_secret_key:                  str = Field(..., validation_alias='JWT_SECRET_KEY')
    jwt_algorithm:                   Literal['HS256', 'HS384', 'HS512'] = 'HS256'
    jwt_issuer:                      str = Field(default='ai-career-genie', min_length=1)
    jwt_audience:                    str = Field(default='ai-career-genie-web', min_length=1)
    jwt_access_token_expire_minutes: int = Field(default=15, gt=0)
    jwt_refresh_token_expire_days:   int = Field(default=7, gt=0)

    # 认证接口限流配置
    login_rate_limit_attempts: int = Field(default=5, ge=1, le=100)
    login_rate_limit_window_seconds: int = Field(default=300, ge=1)
    refresh_rate_limit_attempts: int = Field(default=20, ge=1, le=200)
    refresh_rate_limit_window_seconds: int = Field(default=60, ge=1)

    # Refresh Token Cookie 相关配置
    refresh_token_cookie_name:     str = 'refresh_token'
    refresh_token_cookie_secure:   bool = False
    refresh_token_cookie_samesite: Literal['lax', 'strict', 'none'] = 'lax'
    refresh_token_cookie_path:     str = '/'
    refresh_token_cookie_domain:   str | None = None

    # 简历评审配置
    max_pdf_size: int = 20 * 1024 * 1024
    resume_review_timeout: int = 15 * 60
    default_reviews_count: int = 10
    resume_upload_dir: Path = BASE_DIR / 'data' / 'resumes'
    resume_chunk_size: int = Field(default=6000, gt=0)
    resume_chunk_overlap: int = Field(default=400, ge=0)
    resume_min_text_chars: int = Field(default=200, gt=0)
    resume_review_concurrency: int = Field(default=2, ge=1, le=6)

    # LLM 调用配置
    llm_max_attempts: int = Field(default=2, ge=1, le=5)
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_verify_ssl: bool = True

    # 文档切割相关配置
    chunk_size:            int = 512
    chunk_overlap:         int = 64
    parent_chunk_size:     int = Field(default=1200, gt=0)
    child_chunk_size:      int = Field(default=300, gt=0)
    parent_chunk_overlap:  int = Field(default=120, ge=0)
    child_chunk_overlap:   int = Field(default=40, ge=0)
    stop_words_file:       Path = BASE_DIR / 'app/modules/info_support/resources/哈工大停用词表.txt'

    # RAG 相关配置
    max_contextual_rag_tasks: int = 4
    max_parallel_sub_queries: int = 3
    precise_recall_top_k: int = 10
    vague_recall_top_k: int = 12
    board_per_query_recall_top_k: int = 5
    rerank_max_input_chars: int = 1200
    rerank_top_k: int = 3
    retrieval_k: int = Field(default=20, ge=1)
    candidate_m: int = Field(default=5, ge=1)
    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_search_results: int = Field(default=5, ge=1, le=20)
    health_probe_timeout: float = Field(default=3.0, gt=0)
    qa_checkpoint_postgres: bool = True

    # MCP 服务配置
    kbs_mcp_server_url: str = 'http://localhost:8000/mcp/kbs'
    web_search_mcp_url: str = 'http://localhost:8000/mcp/web-search'
    tavily_api_key:     str = Field(..., validation_alias='TAVILY_API_KEY')
    anysearch_api_key:  str = Field(..., validation_alias='ANYSEARCH_API_KEY')

    default_tenant_id: str = 'tenant_default'

    # 日志配置
    console_log_level: str = 'WARNING'
    file_log_level:    str = 'DEBUG'
    default_log_file:  str = 'api_service.log'

    # 字符编码候选集
    candidate_encodings: list[str] = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'gb18030', 'big5']

    @field_validator('jwt_secret_key')
    @classmethod
    def validate_jwt_secret_key(cls, value: str) -> str:
        if len(value.encode('utf-8')) < 32 or value == 'please-change-me-to-a-long-random-string':
            raise ValueError('JWT_SECRET_KEY 必须替换为至少 32 字节的随机密钥，不能使用示例值')
        return value

    @model_validator(mode='after')
    def validate_cookie_security(self):
        if self.refresh_token_cookie_samesite == 'none' and not self.refresh_token_cookie_secure:
            raise ValueError('SameSite=None 的 Refresh Token Cookie 必须启用 Secure')
        if self.app_env == 'production' and not self.refresh_token_cookie_secure:
            raise ValueError('生产环境必须设置 REFRESH_TOKEN_COOKIE_SECURE=true')
        return self

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / '.env'),
        env_file_encoding='utf-8',
        case_sensitive=False,
        extra='ignore'
    )


# 将配置创建成单例（Singleton）对象
config = Settings()
