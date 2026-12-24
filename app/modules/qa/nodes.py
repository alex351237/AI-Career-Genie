"""
nodes - 知识问答工作流节点

Author: 骆昊
Version: 0.0.1
"""
import asyncio
import hashlib

import uuid6
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sqlalchemy import text

from backend.agents.qa.prompts import *
from backend.agents.qa.state import QAState
from backend.config import settings
from backend.core.llm.config import AgentType
from backend.core.llm.factory import get_llm
from backend.core.logger import logger, setup_logger
from backend.core.memory import (
    compress_to_summary,
    generate_thread_id,
    should_trigger_summary,
    trim_messages_to_window,
)
from backend.core.query_classifier import get_classifier_instance
from backend.core.reranker import RankedDocument, retrieve
from backend.dependencies import async_session_factory
from backend.service.client import call_mcp_tool

current_agent_type = AgentType.QA
general_agent_type = AgentType.GENERAL

_WEEKDAYS_CN = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']


def _current_datetime_str() -> str:
    """返回格式化的当前时间字符串，供注入 Prompt 使用"""
    from datetime import datetime
    now = datetime.now()
    weekday = _WEEKDAYS_CN[now.weekday()]
    return now.strftime(f'%Y年%m月%d日 {weekday} %H:%M')


def _build_full_system_prompt(summary: str | None = None, need_time_info = True) -> str:
    """构建注入了当前时间的 SystemMessage 内容，所有生成节点共用"""
    content = SYSTEM_PROMPT

    # 说明：时间信息应该按需添加
    # 坑点：乱加时间可能会引起冲突和混乱
    if need_time_info:
        content += f'\n\n【当前时间】{_current_datetime_str()}'

    # 说明：摘要也是需要定期更新有过期策略的，一轮对话结束后后台异步更新摘要！！！
    # 坑点：千万不要直接把历史消息塞入系统提示词，容易破坏大模型的角色边界
    if summary:
        content += f'\n\n【历史摘要】\n{summary}'
    return content


_WEB_SEARCH_HINTS = (
    '联网', '联网查询', '联网搜索', '上网查', '上网搜', '网上搜',
    '搜索一下', '可以搜索', '帮我搜', '百度一下', '谷歌一下',
)


def _extract_query_and_web_flag(raw_query: str) -> tuple[str, bool]:
    """
    检测用户消息是否含联网请求指令
    例如：
        用户："Spring AOP 是什么，如果不知道可以联网搜索。"
        返回：("Spring AOP 是什么", True)
    """
    import re
    needs_web = any(h in raw_query for h in _WEB_SEARCH_HINTS)
    if not needs_web:
        return raw_query, False
    clean_query = re.sub(
        r'[，,。.？?！!\s]*(?:如果不知道|不知道的话|不清楚|你可以)?'
        r'\s*(?:可以)?\s*(?:联网|上网|网上)?(?:查询|搜索|搜一下|查一查|百度|谷歌).*$',
        '',
        raw_query,
    ).strip()
    return (clean_query or raw_query), True


_GENERAL_EXACT = {
    '你好', 'hi', 'hello', '嗨', 'hey',
    '谢谢', '谢谢你', '感谢', 'thanks', 'thank you',
    '你是谁', '你叫什么', '你叫什么名字', '你是什么',
    '你能做什么', '你有什么功能', '你能帮我做什么',
    '再见', '拜拜', 'bye',
}

_GENERAL_KEYWORDS = {
    '你是谁', '你叫什么', '你能做什么', '你有什么功能',
    '介绍一下你自己', '自我介绍',
    '今天天气', '天气怎么样',
    '讲个笑话', '说个故事',
    '今天是', '今天几号', '今天是几号', '今天是星期',
    '现在是', '现在几点', '现在时间', '当前时间', '当前日期',
    '几月几号', '星期几', '是几月', '几号了', '日期是', '今天日期',
}


def _rule_classify_general(query: str) -> bool:
    """规则层：是否为闲聊/时间/打招呼等"""
    q = query.strip().lower()
    if q in _GENERAL_EXACT:
        return True
    return any(kw in q for kw in _GENERAL_KEYWORDS)


_SPECIALIZED_KEYWORDS = {
    '课程', '实战', '项目', '案例', '老师', '章节',
    '作业', '课堂', '培训', '我们学的', '课程项目',
    '第几章', '第几节', '训练营',
}


def _rule_classify_specialized(query: str) -> bool:
    """规则层：是否含课程/项目等信号词"""
    q = query.lower()
    return any(kw in q for kw in _SPECIALIZED_KEYWORDS)


_VAGUE_QUERY_HINTS = {
    '没懂', '不懂', '不太懂', '讲讲', '解释一下',
    '啥意思', '什么意思', '看不懂',
}

_BROAD_QUERY_HINTS = {
    '全面', '系统', '总结', '梳理', '路线',
    '对比', '区别', '全景', '有哪些',
}


def _fast_rag_strategy(query: str) -> str:
    """规则快判 RAG 策略"""
    q = query.strip().lower()

    if len(q) <= 6 and any(kw in q for kw in _VAGUE_QUERY_HINTS):
        return 'VAGUE'

    if any(kw in q for kw in _BROAD_QUERY_HINTS):
        return 'BROAD'

    return 'PRECISE'


async def _determine_rag_strategy(query: str) -> str:
    """LLM 精判 RAG 策略（仅在规则判为 VAGUE/BROAD 且问题较长时调用）"""
    try:
        prompt = ChatPromptTemplate.from_template(RAG_STRATEGY_PROMPT)
        llm = get_llm(general_agent_type)
        chain = prompt | llm | StrOutputParser()
        result = await chain.ainvoke({'query': query})

        if result in ('PRECISE', 'VAGUE', 'BROAD'):
            return result
    except Exception as e:
        logger.error(f'classify_query.rag_strategy_failed | {e}')

    return 'PRECISE'


async def _determine_rag_strategy_fast(query: str) -> str:
    """
    两阶段策略判定：
    ① 规则快判 → 若为 PRECISE，直接返回（不调 LLM）
    ② 规则判为 VAGUE/BROAD 且问题较长（≥18字）→ LLM 校正（避免误判）
    ③ 规则判为 VAGUE/BROAD 且问题极短 → 直接相信规则
    """
    strategy = _fast_rag_strategy(query)
    if strategy == 'PRECISE':
        return strategy
    if len(query.strip()) >= 18:
        return await _determine_rag_strategy(query)
    return strategy


# todo：分类可以增加缓存避免同一问题反复调用模型分类
# 节点①：classify_query — Query 类型判断（含历史摘要加载）
async def classify_query_node(state: QAState) -> dict:
    """
    Query 分类节点，决定走哪条处理路径。

    同时负责从 DB 加载当前会话的历史摘要（合并了源码中的 load_memory 节点）。

    返回的 query_type：
      GENERAL  → 跳过 RAG，直接 LLM 回答
      PRECISE  → 直接向量检索
      VAGUE    → 先 HyDE 再检索
      BROAD    → 先 Multi-Query 改写再并行检索
    """
    # 取最后一条 HumanMessage 作为原始输入
    messages = state.get('messages', [])
    raw_query = ''
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            raw_query = str(msg.content)
            break

    # 规则拦截 → 联网指令识别
    original_query, auto_web = _extract_query_and_web_flag(raw_query)

    # 从 DB 加载历史摘要
    existing_summary: str | None = None
    try:
        thread_id = generate_thread_id(state['student_id'], state['session_id'])
        async with async_session_factory() as session:
            result = await session.execute(
                text(
                    'SELECT summary '
                    '  FROM qa_sessions '
                    ' WHERE thread_id = :thread_id'
                ),
                {'thread_id': thread_id},
            )
            row = result.fetchone()
            existing_summary = row[0] if row else None
    except Exception as e:
        logger.error(f'classify_query.load_memory_failed | {e}')

    _base: dict = {
        'original_query': original_query,
        'existing_summary': existing_summary,
        'rewritten_queries': [],
        'hyde_document': None,
        'enable_web_search': auto_web,
    }

    # 准备工作就绪，开始执行三级意图识别
    # 第一级：硬规则（延迟控制 < 1ms）
    # 规则拦截 → GENERAL（闲聊/时间/打招呼）
    if _rule_classify_general(original_query):
        logger.debug(f'classify_query.general_by_rule | query={original_query[:50]}')
        return {**_base, 'query_type': 'GENERAL'}

    # 规则拦截 → 关键词快速通道 → 专业（课程/项目词）
    if _rule_classify_specialized(original_query):
        logger.debug(f'classify_query.specialized_by_keyword | query={original_query[:50]}')
        strategy = await _determine_rag_strategy_fast(original_query)
        logger.debug(f'classify_query.rag_strategy | {strategy=}')
        return {**_base, 'query_type': strategy}

    # 第二级：向量检索和置信度打分（延迟控制 < 50ms）
    # 第三级：模型（二分类）推理（延迟控制约 100~200ms，90% 以上的请求在这里都能完成意图识别）
    label, confidence = await asyncio.to_thread(
        get_classifier_instance().classify,
        original_query
    )

    if label == 'general':
        logger.debug(f'classify_query.general_by_minilm | query={original_query[:50]} | {confidence=}')
        return {**_base, 'query_type': 'GENERAL'}

    # 第四级：调用大模型路由推理（延迟控制 > 500ms，不超过 10% 的请求落到这一级）
    logger.debug(f'classify_query.specialized_by_minilm | query={original_query[:50]} | {confidence=}')
    strategy = await _determine_rag_strategy_fast(original_query)
    logger.debug(f'classify_query.rag_strategy | {strategy=}')
    return {**_base, 'query_type': strategy}


# 节点②：hyde_generate — HyDE 假设文档生成（VAGUE 分支）
async def hyde_generate_node(state: QAState) -> dict:
    """针对模糊 Query，让 LLM 先生成一段假设性回答文档，用该文档的向量代替原始 Query 向量去检索"""
    query = state['original_query']
    messages = state.get('messages', [])

    windowed_messages = trim_messages_to_window(messages)
    history = [message for message in windowed_messages if not isinstance(message, SystemMessage)]

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name='history'),
        ('human', HYDE_PROMPT)
    ])
    llm = get_llm(AgentType.GENERAL)
    chain = prompt | llm | StrOutputParser()
    hyde_content = await chain.ainvoke({
        'history': history,
        'query': query
    })

    logger.debug(f'hyde_generate.done | query={query[:50]} | hyde_doc_length={len(hyde_content)}')
    return {'hyde_document': hyde_content}


# 节点③：multi_query_rewrite — Multi-Query 改写（BROAD 分支）
async def multi_query_rewrite_node(state: QAState) -> dict:
    """针对宽泛/极短 Query，改写为 3-5 个具体子 Query"""
    query = state['original_query']
    messages = state.get('messages', [])

    windowed_messages = trim_messages_to_window(messages, window_size=1)
    history = [message for message in windowed_messages if not isinstance(message, SystemMessage)]

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name='history'),
        ('human', MULTI_QUERY_REWRITE_PROMPT),
    ])
    llm = get_llm(AgentType.GENERAL)
    chain = prompt | llm | StrOutputParser()
    result = await chain.ainvoke({
        'history': history,
        'query': query
    })

    rewritten = [line for line in result.split('\n') if line.strip()]
    # 改写失败时回直接返回原始查询
    if not rewritten:
        rewritten = [query]

    logger.debug(f'multi_query_rewrite.done | original={query} | count={len(rewritten)} | queries={rewritten}')
    return {'rewritten_queries': rewritten}


# 节点④：retrieve — 混合召回 + 精排
async def retrieve_node(state: QAState) -> dict:
    """调用 retrieve() Pipeline 完成检索与精排，直接输出 ranked_chunks"""
    query_type = state.get('query_type', 'PRECISE').upper()
    tenant_id = state['tenant_id']
    original_query = state['original_query']

    # BROAD：并行多 Query 检索，合并去重
    if query_type == 'BROAD' and state.get('rewritten_queries'):
        broad_queries = state['rewritten_queries']

        async def retrieve_one(sub_query: str) -> tuple[list, float]:
            return await retrieve(
                sub_query,
                tenant_id,
                recall_top_k=settings.board_per_query_recall_top_k,
                rerank_top_k=settings.board_per_query_recall_top_k,
            )

        # 给每个子查询单独做一次召回
        results = await asyncio.gather(
            *[retrieve_one(q) for q in broad_queries],
            return_exceptions=True
        )

        # 合并去重
        seen: dict[str, RankedDocument] = {}
        for result in results:
            if not isinstance(result, tuple):
                logger.warning(f'subquery failed. | subquery={broad_queries[results.index(result)]}')
                continue
            docs, _ = result
            for doc in docs:
                key = hashlib.md5(doc.content.encode('utf-8')).hexdigest()
                if key not in seen or doc.score > seen[key].score:
                    seen[key] = doc

        merged = sorted(seen.values(), key=lambda x: x.score, reverse=True)[:settings.rerank_top_k]

    # PRECISE / VAGUE：单路检索
    else:
        if query_type == 'VAGUE' and state.get('hyde_document'):
            query_text = state['hyde_document']
            recall_top_k = settings.vague_recall_top_k
        else:
            query_text = original_query
            recall_top_k = settings.precise_recall_top_k

        merged, _ = await retrieve(
            query_text or '',
            tenant_id,
            recall_top_k=recall_top_k,
            rerank_top_k=settings.rerank_top_k,
        )

    ranked_chunks = [
        {
            'content': doc.content,
            'score': doc.score,
            'metadata': doc.metadata,
        }
        for doc in merged
    ]

    confidence = ranked_chunks[0].get('score', 0.0) if ranked_chunks else 0.0
    # noinspection unresolved-references
    is_high_confidence = confidence >= settings.confidence_threshold

    logger.debug(f'retrieve.done | {query_type=} | ranked={len(ranked_chunks)} | {confidence=} | {is_high_confidence=}')
    return {
        'ranked_chunks': ranked_chunks,
        'confidence': confidence,
        'is_high_confidence': is_high_confidence,
    }


# 节点⑤：高置信度 RAG 生成
async def generate_rag_node(state: QAState) -> dict:
    """高置信度 RAG 生成节点"""
    ranked_chunks = state.get('ranked_chunks', [])
    query = state['original_query']
    messages = state.get('messages', [])
    summary = state.get('existing_summary')

    # 构建知识库上下文与来源列表
    context_parts, sources = [], []
    for i, chunk in enumerate(ranked_chunks, 1):
        context_parts.append(f'【参考{i}】\n{chunk['content']}')
        source_name = chunk.get('metadata', {}).get('source_location', '课程文档')
        if source_name not in sources:
            sources.append(source_name)

    context = '\n\n'.join(context_parts)
    windowed_messages = trim_messages_to_window(messages)
    history = [message for message in windowed_messages if not isinstance(message, SystemMessage)]

    prompt = ChatPromptTemplate.from_messages([
        ('system', _build_full_system_prompt(summary)),
        MessagesPlaceholder(variable_name='history'),
        ('human', RAG_ANSWER_PROMPT),
    ])
    llm = get_llm(current_agent_type)
    chain = prompt | llm | StrOutputParser()

    answer = await chain.ainvoke({
        'history': history,
        'context': context,
        'query': query,
    })
    sources_text = '\n'.join([f'  • {s}' for s in sources])
    final_answer = f'{answer}\n\n**参考来源**\n{sources_text}'

    logger.debug(f'generate_rag.done | answer_length={len(final_answer)}')
    return {
        'answer': final_answer,
        'sources': sources,
        'answer_mode': 'rag',
        'messages': [AIMessage(content=final_answer)],
        'should_summarize': should_trigger_summary(messages),
        'structured_output': {
            'answer': final_answer,
            'sources': sources,
            'confidence': state.get('confidence', 0),
            'answer_mode': 'rag',
        },
    }


# 节点⑥：web_search — Web 搜索补充（低置信度分支）
async def web_search_node(state: QAState) -> dict:
    """
    低置信度分支的 Web 搜索节点。
    知识库置信度不足时，调用 Web Search MCP Server 补充互联网信息。
    MCP Server 不可用时静默降级，返回空列表，不阻断后续生成节点。
    """
    try:
        results = await call_mcp_tool(
            query=state['original_query'],
            max_results=settings.max_search_results
        )
        logger.debug(f'web_search.done | count={len(results)}')
        return {'web_search_results': results}
    except Exception as e:
        logger.error(f'web_search.failed | {e}')

    return {'web_search_results': []}


async def _general_answer(state: QAState, current_prompt: str) -> str:
    query = state['original_query']
    messages = state.get('messages', [])
    summary = state.get('existing_summary')

    # Web 搜索结果注入
    web_results = state.get('web_search_results') or []
    web_context = ''
    if web_results:
        web_context = '\n'.join(
            f'[{i}] {result.get('title', '')}（{result.get('url', '')}）\n'
            f'{result.get('snippet', '')}'
            for i, result in enumerate(web_results, 1)
        )

    windowed_messages = trim_messages_to_window(messages)
    history = [message for message in windowed_messages if not isinstance(message, SystemMessage)]

    prompt = ChatPromptTemplate.from_messages([
        ('system', _build_full_system_prompt(summary)),
        MessagesPlaceholder(variable_name='history'),
        ('human', current_prompt),
    ])
    llm = get_llm(current_agent_type)
    chain = prompt | llm | StrOutputParser()
    return await chain.ainvoke({
        'history': history,
        'query': query,
        'web_context': web_context,
    })


# 节点⑦：低置信度 LLM 直答（含 Web 搜索补充）
async def generate_direct_node(state: QAState) -> dict:
    """低置信度大模型直接回答"""
    web_results = state.get('web_search_results') or []
    web_sources = [result.get('url', '') for result in web_results if result.get('url')]

    answer = await _general_answer(state, DIRECT_ANSWER_PROMPT)

    if web_sources:
        final_answer = answer
        answer_mode = 'web_augmented'
    else:
        final_answer = f'{answer}\n\n**说明**：以上为 AI 基于通用知识的回答，课程知识库中暂无相关内容。'
        answer_mode = 'llm_direct'

    logger.debug(f'generate_direct.done | answer_length={len(final_answer)} | web_sources={len(web_sources)}')

    return {
        'answer': final_answer,
        'sources': web_sources,
        'answer_mode': answer_mode,
        'messages': [AIMessage(content=final_answer)],
        'should_summarize': should_trigger_summary(state.get('messages', [])),
        'structured_output': {
            'answer': final_answer,
            'sources': web_sources,
            'confidence': state.get('confidence', 0),
            'answer_mode': answer_mode,
        },
    }


# 节点⑧：通用问题直答（跳过 RAG）
async def generate_general_node(state: QAState) -> dict:
    """
    通用问题直答节点
    场景：打招呼、问时间、闲聊等与课程无关的问题。
    说明：联网模式下若 web_search_results 非空，注入搜索结果提供时效性信息。
    """
    web_results = state.get('web_search_results') or []
    web_sources = [result.get('url', '') for result in web_results if result.get('url')]


    answer = await _general_answer(state, GENERAL_ANSWER_PROMPT)

    answer_mode = 'web_augmented' if web_sources else 'general'
    logger.debug(f'generate_general.done | answer_length={len(answer)} | web_sources={len(web_sources)}')

    return {
        'answer': answer,
        'sources': web_sources,
        'answer_mode': answer_mode,
        'messages': [AIMessage(content=answer)],
        'should_summarize': should_trigger_summary(state.get('messages', [])),
        'structured_output': {
            'answer': answer,
            'sources': web_sources,
            'confidence': 1.0,
            'answer_mode': answer_mode,
        },
    }


# 节点⑨：enqueue_pending — 低置信度问题入队
async def enqueue_pending_node(state: QAState) -> dict:
    """
    将低置信度问题写入 knowledge_pending_queue，供教师审查补充知识库。
    ON CONFLICT DO NOTHING：幂等写入，同一问题重复触发不会产生重复记录。
    失败静默，不影响已生成的回答。返回 {} 不修改 State。
    """
    try:
        async with async_session_factory() as session:
            async with session.begin():
                await session.execute(
                    text(
                        '''
                        INSERT INTO knowledge_pending_queue
                            (id, tenant_id, question, student_id, confidence, status)
                        VALUES
                            (:id, :tenant_id, :question, :student_id, :confidence, 'pending')
                        ON CONFLICT DO NOTHING
                        '''
                    ),
                    {
                        'id': str(uuid6.uuid7()),
                        'tenant_id': state['tenant_id'],
                        'question': state['original_query'],
                        'student_id': state['student_id'],
                        'confidence': state.get('confidence', 0.0),
                    },
                )
        logger.debug(f'enqueue_pending.done | question={state['original_query'][:50]} | confidence={state.get("confidence", 0)}')
    except Exception as e:
        logger.error(f'enqueue_pending.failed | {e}')

    return {}


# 节点⑩：save_memory — 记忆保存
async def save_memory_node(state: QAState) -> dict:
    """
    记忆保存节点：条件触发摘要压缩 + 写回 qa_sessions 表。

    should_summarize=True（对话超过 10 轮）时先压缩历史再写库。
    两步均失败静默，不中断流程。返回 {} 不修改 State。
    """
    messages = state.get('messages', [])
    user_id = state['student_id']
    session_id = state['session_id']
    tenant_id = state['tenant_id']
    thread_id = generate_thread_id(user_id, session_id)
    summary = state.get('existing_summary')

    # 条件触发摘要压缩
    if state.get('should_summarize', False):
        try:
            summary = await compress_to_summary(
                messages=messages,
                existing_summary=summary,
            )
            logger.debug(f'save_memory.summary_compressed | {thread_id=}')
        except Exception as e:
            logger.error(f'save_memory.compress_failed | {e}')

    try:
        async with async_session_factory() as session:
            async with session.begin():
                await session.execute(
                    text(
                        '''
                        INSERT INTO qa_sessions
                            (id, tenant_id, student_id, thread_id, summary, summary_version)
                        VALUES 
                            (:id, :tenant_id, :student_id, :thread_id, :summary, 1)
                        ON CONFLICT (thread_id) DO UPDATE
                           SET summary         = EXCLUDED.summary
                             , summary_version = qa_sessions.summary_version + 1
                        '''
                    ),
                    {
                        'id': str(uuid6.uuid7()),
                        'tenant_id': tenant_id,
                        'student_id': user_id,
                        'thread_id': thread_id,
                        'summary': summary,
                    },
                )
    except Exception as e:
        logger.error(f'save_memory.db_write_failed | {e}')

    return {}


async def main():
    setup_logger(console_level='DEBUG')

    # async def kang_classify_query():
    #     state = QAState(
    #         user_id='01a18a5d-7136-717a-824b-4eb6354d0bc6',
    #         session_id='session_001',
    #         messages=[
    #             HumanMessage(content='天空为什么是蓝色的？')
    #         ]
    #     )
    #     result = await classify_query_node(state)
    #     state.update(result)
    #     print(state)
    #
    # async def kang_hyde_query():
    #     state = QAState(
    #         original_query='再详细解释一下',
    #         messages=[
    #             HumanMessage(content='为什么要讲极限？'),
    #             AIMessage(content='极限是微积分的基础概念。')
    #         ],
    #         user_id='01a18a5d-7136-717a-824b-4eb6354d0bc6',
    #         session_id='session_001',
    #     )
    #     result = await hyde_generate_node(state)
    #     state.update(result)
    #     print(state)

    # async def kang_rewrite_query():
    #     state = QAState(
    #         original_query='课程',
    #         messages=[
    #             HumanMessage(content='课程'),
    #             AIMessage(content='极限是微积分的基础概念。')
    #         ],
    #         user_id='01a18a5d-7136-717a-824b-4eb6354d0bc6',
    #         tenant_id=settings.default_tenant_id,
    #         session_id='session_002',
    #         enable_web_search=True,
    #     )
    #     result = await multi_query_rewrite_node(state)
    #     state.update(result)
    #     result = await retrieve_node(state)
    #     state.update(result)
    #     result = await web_search_node(state)
    #     state.update(result)
    #     result = await generate_direct_node(state)
    #     state.update(result)
    #     result = await enqueue_pending_node(state)
    #     state.update(result)
    #     await save_memory_node(state)
    #     print(state)

    # await kang_classify_query()
    # await kang_hyde_query()
    # await kang_rewrite_query()


if __name__ == '__main__':
    asyncio.run(main())
