"""
factory - 大模型创建工厂

Author: alex august
Date    :2026/11/27
describe:
"""
from typing import Any

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import config
from app.core.llm.config import LLM_ROUTING, AgentType, LLMConfig


class LLMFactory:
    """LLM 工厂类：按 AgentType 加载配置并创建模型"""

    # 客户端按需创建并复用，TLS 校验与超时统一由配置控制。
    _http_client: httpx.Client | None = None
    _http_async_client: httpx.AsyncClient | None = None

    @classmethod
    def _get_http_clients(cls) -> tuple[httpx.Client, httpx.AsyncClient]:
        timeout = httpx.Timeout(config.llm_timeout_seconds)
        if cls._http_client is None:
            cls._http_client = httpx.Client(verify=config.llm_verify_ssl, timeout=timeout)
        if cls._http_async_client is None:
            cls._http_async_client = httpx.AsyncClient(verify=config.llm_verify_ssl, timeout=timeout)
        return cls._http_client, cls._http_async_client

    @classmethod
    async def close_clients(cls) -> None:
        """应用关闭时释放共享 HTTP 客户端。"""
        if cls._http_async_client is not None:
            await cls._http_async_client.aclose()
            cls._http_async_client = None
        if cls._http_client is not None:
            cls._http_client.close()
            cls._http_client = None

    @classmethod
    def get_config(cls, agent_type: AgentType | str) -> LLMConfig:
        """加载并校验 Agent 对应的 LLM 配置"""
        available_types = list(LLM_ROUTING.keys())
        try:
            resolved_agent_type = AgentType(agent_type.lower()) if isinstance(agent_type, str) else agent_type
        except ValueError:
            raise ValueError(f'Unknown agent type: {agent_type}, available: {available_types}')

        if resolved_agent_type not in LLM_ROUTING:
            raise ValueError(f'Unknown agent type: {agent_type}, available: {available_types}')

        return LLM_ROUTING[resolved_agent_type]

    @classmethod
    def _get_provider_params(cls, provider: str) -> dict[str, Any]:
        """获取模型提供商相关参数"""
        providers_map = {
            'deepseek': {
                'model_provider': 'openai',
                'api_key': config.deepseek_api_key,
                'base_url': config.deepseek_base_url,
            },
            'openai': {
                'model_provider': 'openai',
                'api_key': config.openai_api_key,
                'base_url': config.openai_base_url,
            },
        }
        if provider not in providers_map:
            raise ValueError(f'Unknown provider: {provider}')
        return providers_map[provider]

    @classmethod
    def get_llm(cls, agent_type: AgentType | str) -> BaseChatModel:
        """创建普通对话模型"""
        llm_config = cls.get_config(agent_type)

        http_client, http_async_client = cls._get_http_clients()
        params: dict[str, Any] = {
            'model': llm_config.model,
            'temperature': llm_config.temperature,
            'max_tokens': llm_config.max_tokens,
            'http_client': http_client,
            'http_async_client': http_async_client,
        }

        # 仅 DeepSeek 支持 thinking 开关；OpenAI 兼容端点收到该字段可能返回 400。
        if llm_config.provider == 'deepseek' and not llm_config.thinking:
            params['extra_body'] = {'thinking': {'type': 'disabled'}}

        params |= cls._get_provider_params(llm_config.provider)

        return init_chat_model(**params)

    @classmethod
    def get_structured_llm(cls, agent_type: AgentType | str, schema: type[BaseModel]):
        """创建结构化输出模型（强制返回符合 schema 的对象）"""
        model = cls.get_llm(agent_type)
        # 说明：method='function_calling' 是兼容性较好的做法
        return model.with_structured_output(schema, method='function_calling')


def get_llm(agent_type: AgentType | str) -> BaseChatModel:
    """创建大语言模型对象"""
    return LLMFactory.get_llm(agent_type)


def get_structured_llm(agent_type: AgentType | str, schema: type[BaseModel]):
    """创建结构化输出的大语言模型对象"""
    return LLMFactory.get_structured_llm(agent_type, schema)
