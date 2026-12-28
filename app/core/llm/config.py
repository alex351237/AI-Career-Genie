"""
config - 大模型相关配置

Author: alex august
Date    :2026/11/27
describe:
"""
from dataclasses import dataclass
from enum import StrEnum, auto, unique

from app.config import config


@unique
class ModelType(StrEnum):
    """模型类型（取值来自项目配置，一处修改全局生效）"""
    DEEPSEEK_CHAT = config.deepseek_model_chat
    DEEPSEEK_REASONER = config.deepseek_model_reasoner
    OPENAI_CHAT = config.openai_model_chat
    OPENAI_REASONER = config.openai_model_reasoner


@unique
class AgentType(StrEnum):
    """智能体类型（决定路由到哪个模型及对应的生成参数）"""
    QA = auto()
    EXAM = auto()
    RESUME = auto()
    INTERVIEW = auto()
    GENERAL = auto()
    UNKNOWN = ''


@dataclass
class LLMConfig:
    """单个 Agent 的 LLM 配置"""
    provider: str
    model: str
    max_tokens: int = 2048
    temperature: float = 0.0
    streaming: bool = False
    thinking: bool = False


# 大模型路由：AgentType -> LLMConfig
LLM_ROUTING: dict[AgentType, LLMConfig] = {
    AgentType.QA: LLMConfig(
        provider='deepseek',
        model=ModelType.DEEPSEEK_CHAT,
        max_tokens=2048,
        temperature=0.1,
        streaming=True,
    ),
    AgentType.RESUME: LLMConfig(
        provider='deepseek',
        model=ModelType.DEEPSEEK_CHAT,
        max_tokens=8192,
        temperature=0.0,
        streaming=False,
    ),
    AgentType.GENERAL: LLMConfig(
        provider='deepseek',
        model=ModelType.DEEPSEEK_CHAT,
        max_tokens=1024,
        temperature=0.2,
        streaming=False,
    ),
    AgentType.EXAM: LLMConfig(
        provider='deepseek',
        model=ModelType.DEEPSEEK_REASONER,
        max_tokens=4096,
        temperature=0.0,
        streaming=False,
    ),
    AgentType.INTERVIEW: LLMConfig(
        provider='deepseek',
        model=ModelType.DEEPSEEK_REASONER,
        max_tokens=2048,
        temperature=0.5,
        streaming=True,
    ),
}
