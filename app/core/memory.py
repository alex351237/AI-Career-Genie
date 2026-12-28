"""
memory - MemorySaver 管理与上下文压缩

Author: alex august
Date    :2026/11/27
describe:
"""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver

from app.core.llm.config import AgentType
from app.core.llm.factory import get_llm
from app.core.logger import logger

SUMMARY_PROMPT = '''
请将以下求职对话压缩为结构化求职者上下文摘要。

【压缩规则】
必须保留：用户明确不理解的求职知识点 / 反复出现的薄弱点 / 目标岗位与项目背景新增信息
选择性保留：已掌握知识点（简短标注）/ 求职准备进度
可以丢弃：已在上次摘要记录的内容 / 闲聊 / 已解决且理解的问题

【上一次摘要】
{previous_summary}

【本次新增对话】
{new_conversations}

请直接输出摘要文本，不要加任何前缀。
'''

# 每个 Agent 有独立的 MemorySaver 实例
_memory_savers: dict[AgentType, MemorySaver] = {}


def get_memory_saver(agent_type: AgentType) -> MemorySaver:
    """获取指定 Agent 类型的 MemorySaver 单例"""
    if agent_type not in _memory_savers:
        _memory_savers[agent_type] = MemorySaver()
        logger.debug(f'memory.saver_initialized | agent={agent_type}')
    return _memory_savers[agent_type]


def generate_thread_id(user_id: str, session_id: str, tenant_id: str | None = None) -> str:
    """生成 Thread ID；传入租户后可避免多租户会话碰撞。"""
    tenant_scope = f'tenant_{tenant_id}_' if tenant_id else ''
    return f'{tenant_scope}user_{user_id}_session_{session_id}'


def build_config(user_id: str, session_id: str, tenant_id: str | None = None) -> dict:
    """构建 LangGraph 调用所需的 config 字典。"""
    return {
        'configurable': {
            'thread_id': generate_thread_id(user_id, session_id, tenant_id),
        }
    }


def trim_messages_to_window(
        messages: list[BaseMessage],
        window_size: int = 3,
        need_system_messages: bool = True,
) -> list[BaseMessage]:
    """滑动窗口裁剪，保留最近指定轮次的对话"""
    system_messages = [m for m in messages if isinstance(m, SystemMessage)]
    dialogue_messages = [m for m in messages if not isinstance(m, SystemMessage)]

    max_dialogue_messages = window_size * 2

    if len(dialogue_messages) <= max_dialogue_messages:
        return messages

    trimmed_messages = dialogue_messages[-max_dialogue_messages:]

    logger.debug(f'memory.window_trimmed | original={len(dialogue_messages)} | kept={len(trimmed_messages)}')
    if need_system_messages:
        return system_messages + trimmed_messages
    return trimmed_messages


def should_trigger_summary(
        messages: list[BaseMessage],
        threshold: int = 10,
) -> bool:
    """根据对话轮数是否超过阈值判断是否触发摘要压缩"""
    dialogue_count = sum(
        1 for m in messages
        if isinstance(m, HumanMessage | AIMessage)
    )
    return dialogue_count >= threshold * 2


def _format_message(message: BaseMessage) -> str:
    """把消息格式化为 Human/AI 前缀的文本"""
    role = 'Human' if isinstance(message, HumanMessage) else 'AI'
    return f'{role}: {message.content}'


async def compress_to_summary(
        messages: list[BaseMessage],
        existing_summary: str | None = None,
) -> str:
    """将历史对话压缩为结构化学员画像摘要"""
    conversation_text = '\n'.join(
        _format_message(message)
        for message in messages
        if isinstance(message, HumanMessage | AIMessage)
    )

    prompt = ChatPromptTemplate.from_template(SUMMARY_PROMPT)
    llm = get_llm(AgentType.GENERAL)
    chain = prompt | llm | StrOutputParser()
    summary = await chain.ainvoke({
        'previous_summary': existing_summary or '（无历史摘要）',
        'new_conversations': conversation_text,
    })

    logger.debug(f'memory.summary_generated | input_messages={len(messages)} | summary_len={len(summary)}')
    return summary
