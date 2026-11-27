"""
factory - 大模型创建工厂

Author  :Alex Aug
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

    # 说明：如果项目部署在公司内网且使用了自签证书的 API 中转站/网关，
    # 不配置 verify=False 时 HTTPS 请求会直接抛出 SSLError。
    _http_client = httpx.Client(verify=False)
    _http_async_client = httpx.AsyncClient(verify=False)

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

        params: dict[str, Any] = {
            'model': llm_config.model,
            'temperature': llm_config.temperature,
            'max_tokens': llm_config.max_tokens,
            'http_client': cls._http_client,
            'http_async_client': cls._http_async_client,
        }

        # 非思考模型：显式关闭思考模式，避免 DeepSeek 推理模型延迟
        if not llm_config.thinking:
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
