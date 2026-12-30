"""
nodes - 模拟面试各节点实现

Author: alex august
Date    :2026/11/27 18:59
describe:
"""

import asyncio
import json
import re
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from sqlalchemy import text

from app.config import config
from app.core.llm.config import AgentType
from app.core.llm.factory import get_llm, get_structured_llm
from app.core.logger import logger
from app.core.memory import (
    compress_to_summary,
    generate_thread_id,
    should_trigger_summary,
    trim_messages_to_window,
)
from app.dependencies import async_session_factory
from app.modules.interview.prompts import (
    CLOSING_PROMPT,
    EVALUATE_ANSWER_PROMPT,
    EVALUATE_THINK_PROMPT,
    GENERATE_REPORT_PROMPT,
    INTRO_EVAL_TECH_FIRST_PROMPT,
    PROJECT_PROMPT,
    STAGE_TRANSITION_PROMPTS,
    SYSTEM_PROMPT,
    TECH_BASE_GENERATE_PROMPT,
    TECH_BASE_PROMPT,
    WARMUP_PROMPT,
)
from app.modules.interview.state import (
    AnswerQuality,
    InterviewReport,
    InterviewStage,
    InterviewState,
)

DEFAULT_MAX_TURNS = 40          # 一场面试的总轮数上限（兜底防止无限进行）
MAX_FOLLOWUP_PER_QUESTION = 2   # 同一道题最多追问几次
TECH_QUESTIONS_TO_ASK = 8       # 技术基础阶段希望覆盖的题目数
QUESTION_BANK_SIZE = 12         # 题库上限（与技术阶段最大轮数一致，避免无谓的上下文膨胀）

ANSWER_PREVIEW = 800            # 回答截断长度（控制 prompt token）
INTRO_PREVIEW = 500             # 自我介绍截断长度
REPORT_CONVERSATION_PREVIEW = 4000  # 报告阶段对话截断长度

# 各阶段「最少 / 最多」轮数
STAGE_MIN_TURNS = {
    InterviewStage.WARMUP.value: 1,     # 热身至少 1 轮（自我介绍完即可推进）
    InterviewStage.TECH_BASE.value: 6,  # 技术环节至少 6 轮
    InterviewStage.PROJECT.value: 2,    # 项目环节至少 2 轮
    InterviewStage.CLOSING.value: 2,    # 反问环节至少 2 轮
}

STAGE_MAX_TURNS = {
    InterviewStage.WARMUP.value: 4,      # 热身最多 4 轮（避免卡住）
    InterviewStage.TECH_BASE.value: 12,  # 技术环节最多 12 轮
    InterviewStage.PROJECT.value: 14,    # 项目环节最多 14 轮
    InterviewStage.CLOSING.value: 4,     # 反问环节最多 4 轮
}

# 学员主动要求结束面试时命中的关键词
FORCE_END_KEYWORDS = ('结束面试', '不想继续', '面试结束', '结束吧', '到此为止')

# 明确表示「不会」的短语（短回答命中即跳过 LLM 评估）
NO_ANSWER_KEYWORDS = ('不知道', '不清楚', '没学过', '不会', '不了解', '没接触')


# ──────────────────────────────────────────────────────────────
# 通用小工具
# ──────────────────────────────────────────────────────────────

def _msg_text(msg: BaseMessage | None) -> str:
    """安全提取消息文本，兼容 str 和 list（多模态）content"""
    if msg is None:
        return ''
    content = getattr(msg, 'content', '')
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get('text') or part.get('content') or ''))
        return ''.join(parts)
    return '' if content is None else str(content)


def _get_last_student_answer(messages: list) -> str:
    """提取消息列表中最后一条学员（Human）消息的文本"""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _msg_text(msg).strip()
    return ''


def _get_last_interviewer_text(messages: list) -> str:
    """提取消息列表中最后一条面试官（AI）消息的文本"""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return _msg_text(msg).strip()
    return ''


def _extract_last_question(text: str) -> str:
    """
    从面试官回复中截出「最后一个问句」。

    面试官回复通常带上一题反馈 + 新问题，直接把整段当题干会让评估被反馈内容干扰；
    这里取最后一个问号所在的句子，取不到时退回全文。
    """
    text = (text or '').strip()
    if not text:
        return ''
    idx = max(text.rfind('？'), text.rfind('?'))
    if idx < 0:
        return text
    start = 0
    for sep in ('\n', '。', '！', '!', '；', ';'):
        start = max(start, text.rfind(sep, 0, idx) + 1)
    return text[start:idx + 1].strip() or text


def _advance_turn_counters(state: InterviewState) -> dict:
    """本轮真实发生 → 总轮数 / 阶段轮数各 +1"""
    return {
        'total_turn_count': state.get('total_turn_count', 0) + 1,
        'stage_turn_count': state.get('stage_turn_count', 0) + 1,
    }


def _as_list(value) -> list:
    """把 DB / 大模型返回的 tags 统一成 list（可能是 JSON 字符串或逗号分隔文本）"""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, tuple):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith('['):
            try:
                parsed = json.loads(raw)
                return [str(v).strip() for v in parsed if str(v).strip()] if isinstance(parsed, list) else [raw]
            except json.JSONDecodeError:
                return [raw]
        return [part.strip() for part in re.split(r'[,，、/]', raw) if part.strip()]
    return [str(value).strip()]


def _make_question(qid, content, difficulty: str = 'medium', tags=None) -> dict | None:
    """构造统一格式的题目 dict；内容为空返回 None"""
    content = str(content or '').strip()
    if not content:
        return None
    return {
        'id': str(qid),
        'content': content,
        'difficulty': str(difficulty or 'medium'),
        'tags': _as_list(tags),
        'asked': False,
    }


def _dedupe_questions(questions: list[dict]) -> list[dict]:
    """按题干去重（忽略空白与大小写），保留首次出现的顺序"""
    seen: set[str] = set()
    result: list[dict] = []
    for q in questions:
        key = re.sub(r'\s+', '', str(q.get('content', ''))).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(q)
    return result


def _normalize_projects(raw_projects) -> list[dict]:
    """
    把简历项目统一成 {name, role, tech_stack, highlights, description} 结构。

    项目名去重（重名加序号）：projects_asked 是按名字记录的，
    若两个项目同名，len(projects_asked) 永远小于 len(projects)，项目阶段会卡住。
    """
    result: list[dict] = []
    seen_names: dict[str, int] = {}
    for idx, item in enumerate(raw_projects or []):
        if not isinstance(item, dict):
            continue
        name = str(item.get('name') or item.get('project_name') or f'项目{idx + 1}').strip()
        if name in seen_names:
            seen_names[name] += 1
            name = f'{name}（{seen_names[name]}）'
        else:
            seen_names[name] = 1
        result.append({
            **item,
            'name': name,
            'role': str(item.get('role') or '开发者'),
            'tech_stack': _as_list(item.get('tech_stack')),
            'highlights': _as_list(item.get('highlights')),
            'description': str(item.get('description') or ''),
        })
    return result


def _mark_asked(bank: list[dict], asked_question: dict) -> list[dict]:
    """
    返回把指定题目标记为已问的新题库（不修改原列表）。

    按对象身份匹配（asked_question 一定来自 bank），这样即使题库项缺少 id 也能正确标记。
    """
    return [
        {**q, 'asked': True} if q is asked_question else q
        for q in bank
    ]


def _parse_questions_json(raw: str) -> list:
    """
    解析大模型返回的题目 JSON。

    兼容三种情况：```json 包裹、JSON 前后夹带说明文字、顶层是 {"questions": [...]} 的 dict。
    解析失败统一返回 []，由调用方降级。
    """
    raw = (raw or '').strip()
    if not raw:
        return []

    if '```' in raw:
        for part in raw.split('```'):
            part = part.strip()
            if part.startswith('json'):
                part = part[4:].strip()
            if part.startswith('[') or part.startswith('{'):
                raw = part
                break

    start, end = raw.find('['), raw.rfind(']')
    if start >= 0 and end > start:
        raw = raw[start:end + 1]

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []

    if isinstance(data, dict):
        for key in ('questions', 'data', 'items'):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            return []

    return data if isinstance(data, list) else []


def _parse_quality(raw: str) -> str:
    """把大模型返回的质量标签解析成 AnswerQuality 枚举值"""
    text = (raw or '').strip().lower()
    if 'no_answer' in text or 'no answer' in text or '未作答' in text:
        return AnswerQuality.NO_ANSWER.value
    if 'excellent' in text or '优秀' in text:
        return AnswerQuality.EXCELLENT.value
    if 'weak' in text or '较弱' in text:
        return AnswerQuality.WEAK.value
    return AnswerQuality.ADEQUATE.value


def _is_no_answer(answer: str) -> bool:
    """
    短回答且以「不知道」类短语为主 → 判定未作答，省一次 LLM 调用。

    不能用简单的 `kw in text`：像「不会过拟合」这样的正常回答也会命中「不会」。
    这里要求去掉标点后整体很短，且以否定短语（允许前面有「我」）开头。
    """
    text = (answer or '').strip()
    if not text:
        return True

    compact = re.sub(r'[\s，。,.!！?？~～、；;：:]+', '', text)
    for kw in NO_ANSWER_KEYWORDS:
        if compact.startswith(kw) or compact.startswith('我' + kw):
            if len(compact) <= len(kw) + 2:
                return True
    return False


# ──────────────────────────────────────────────────────────────
# LLM 出题 & DB 读取
# ──────────────────────────────────────────────────────────────

async def _generate_questions_by_llm(target_position: str, count: int = 8) -> list:
    """
    根据目标岗位用大模型动态生成技术面试题，作为 DB 题库的替代/补充

    返回题目字典列表；任何异常都降级为 []（不影响面试主流程）
    """
    if not target_position:
        return []

    try:
        prompt = TECH_BASE_GENERATE_PROMPT.format(position=target_position, count=count)
        llm = get_llm(AgentType.INTERVIEW)
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        questions_raw = _parse_questions_json(_msg_text(response))

        result: list[dict] = []
        for idx, item in enumerate(questions_raw):
            if not isinstance(item, dict):
                continue
            question = _make_question(
                f'llm_{idx}',
                item.get('content'),
                item.get('difficulty', 'medium'),
                item.get('tags') or [target_position],
            )
            if question:
                result.append(question)

        result = _dedupe_questions(result)
        logger.info('generate_questions_llm.done', count=len(result), position=target_position)
        return result
    except Exception as e:
        logger.warning(f'generate_questions_llm.failed | {e}')
        return []


async def _fetch_resume(resume_review_id: str, tenant_id: str, student_id: str) -> dict:
    """按 resume_review_id 从 resume_reviews 表读当前用户、当前租户的简历结构化数据"""
    try:
        async with async_session_factory() as session:
            result = await session.execute(
                text(
                    'SELECT structured_data FROM resume_reviews '
                    'WHERE id = :id AND tenant_id = :tenant_id AND student_id = :student_id'
                ),
                {'id': resume_review_id, 'tenant_id': tenant_id, 'student_id': student_id},
            )
            row = result.mappings().fetchone()
        if not row or not row['structured_data']:
            return {}

        structured = row['structured_data']
        if not isinstance(structured, dict):
            structured = json.loads(structured)
        if not isinstance(structured, dict):
            return {}

        return {
            'resume_projects': _normalize_projects(structured.get('projects')),
            'resume_skills': _as_list(structured.get('skills_list')),
        }
    except Exception as e:
        logger.error(f'load_context.resume_load_failed | {e}')
        return {}


async def _fetch_questions(target_position: str, tenant_id: str) -> list:
    """从 interview_questions 表查当前租户的岗位题库（该岗位优先，general 通用题兜底）"""
    try:
        async with async_session_factory() as session:
            result = await session.execute(
                text("""
                    SELECT id, content, difficulty, tags
                    FROM interview_questions
                    WHERE tenant_id = :tenant_id
                      AND (target_position = :target OR target_position = 'general')
                      AND is_active = TRUE
                    ORDER BY
                        CASE difficulty
                            WHEN 'medium' THEN 1
                            WHEN 'easy'   THEN 2
                            ELSE 3
                        END,
                        RANDOM()
                    LIMIT 20
                """),
                {'target': target_position, 'tenant_id': tenant_id},
            )
            rows = result.mappings().all()

        questions = [
            _make_question(r['id'], r['content'], r['difficulty'], r['tags'])
            for r in rows
        ]
        return [q for q in questions if q]
    except Exception as e:
        logger.warning('load_context.question_bank_failed', error=str(e))
        return []


async def _fetch_summary(thread_id: str, tenant_id: str) -> str | None:
    """读历史对话摘要（长对话压缩后存在 interview_sessions.summary）"""
    try:
        async with async_session_factory() as session:
            result = await session.execute(
                text(
                    'SELECT summary FROM interview_sessions '
                    'WHERE thread_id = :tid AND tenant_id = :tenant_id'
                ),
                {'tid': thread_id, 'tenant_id': tenant_id},
            )
            row = result.mappings().fetchone()
        return row['summary'] if row else None
    except Exception as e:
        logger.warning('load_context.summary_load_failed', error=str(e))
        return None


# ──────────────────────────────────────────────────────────────
# 节点：上下文加载
# ──────────────────────────────────────────────────────────────

async def load_context_node(state: InterviewState) -> dict:
    """
    上下文加载节点（每轮第一个执行）

    每轮都执行：加载历史摘要（from DB）
    首轮额外执行：初始化 State、加载简历联动数据、生成/查询题库

    读取 state：
        student_id / session_id         定位会话（拼 thread_id）
        total_turn_count                判断是否首轮（==0 即首轮）
        resume_review_id                首轮用它读简历联动数据（可为空）
        target_position                 首轮用它生成/查询题库
        resume_projects / resume_skills 首轮的兜底初始值
    返回（合并进 state）：
        首轮：current_stage / 各计数 / question_bank / resume_projects / resume_skills
              / existing_summary 等一整套初始化
        非首轮：只刷新 existing_summary
    """
    student_id = str(state.get('student_id') or '').strip()
    session_id = str(state.get('session_id') or '').strip()
    tenant_id = str(state.get('tenant_id') or config.default_tenant_id).strip()
    if not student_id or not session_id:
        # 直接抛错而不是静默返回 {}，否则后续 save_* 节点会以 KeyError 形式失败，难以定位
        raise ValueError('模拟面试缺少 student_id / session_id，无法定位会话')

    thread_id = generate_thread_id(student_id, session_id, tenant_id)

    is_first_turn = state.get('total_turn_count', 0) == 0
    updates: dict = {}

    if is_first_turn:
        target_position = str(state.get('target_position') or '').strip()
        resume_review_id = state.get('resume_review_id')

        async def _noop_resume() -> dict:
            return {}

        # 四路 I/O 并行：简历结构化数据 / DB 题库 / LLM 出题 / 历史摘要
        resume_coro = (
            _fetch_resume(resume_review_id, tenant_id, student_id)
            if resume_review_id else _noop_resume()
        )
        resume_data, db_questions, llm_questions, existing_summary = await asyncio.gather(
            resume_coro,
            _fetch_questions(target_position, tenant_id),
            _generate_questions_by_llm(target_position),
            _fetch_summary(thread_id, tenant_id),
        )

        # 大模型题优先（更贴岗位），DB 题补充；统一去重并限制题库大小
        question_bank = _dedupe_questions(
            (llm_questions or []) + (db_questions or [])
        )[:QUESTION_BANK_SIZE]

        projects = resume_data.get('resume_projects') if resume_data else None
        skills = resume_data.get('resume_skills') if resume_data else None

        updates.update({
            'current_stage': InterviewStage.WARMUP.value,
            'stage_turn_count': 0,
            'total_turn_count': 0,
            'followup_count': 0,
            'projects_asked': [],
            'project_synthesis_asked': False,
            'last_answer_quality': AnswerQuality.ADEQUATE.value,
            'max_turns': state.get('max_turns') or DEFAULT_MAX_TURNS,
            'current_question': None,
            'report': None,
            'fallback_used': False,
            'should_summarize': False,
            'resume_projects': _normalize_projects(projects or state.get('resume_projects')),
            'resume_skills': _as_list(skills or state.get('resume_skills')),
            'question_bank': question_bank,
            'existing_summary': existing_summary,
        })

        if resume_data:
            logger.info('load_context.resume_loaded', projects=len(updates['resume_projects']))
        logger.info('load_context.question_bank_loaded', count=len(question_bank))
    else:
        # 非首轮：只刷新摘要
        updates['existing_summary'] = await _fetch_summary(thread_id)

    return updates


# ──────────────────────────────────────────────────────────────
# 节点：阶段推进判断
# ──────────────────────────────────────────────────────────────

def _tech_questions_exhausted(state: InterviewState) -> bool:
    """技术题库是否已问完（题库为空也视为问完）"""
    bank = state.get('question_bank') or []
    return not bank or all(q.get('asked', False) for q in bank)


def _check_advance_condition(stage: str, state: InterviewState) -> bool:
    """判断当前阶段「内容上」是否满足推进条件（轮数已达下限后才调用）"""
    if stage == InterviewStage.WARMUP.value:
        return True

    if stage == InterviewStage.TECH_BASE.value:
        bank = state.get('question_bank') or []
        asked_count = sum(1 for q in bank if q.get('asked', False))
        return asked_count >= min(TECH_QUESTIONS_TO_ASK, len(bank))

    if stage == InterviewStage.PROJECT.value:
        # 与 _respond_project 用同一套归一化逻辑，保证项目数量口径一致
        projects = _normalize_projects(state.get('resume_projects'))
        if not projects:
            return True
        projects_asked = state.get('projects_asked') or []
        if len(projects_asked) < len(projects):
            return False
        # 所有项目都问过之后，再补一道综合题，避免最后一个项目刚问完就草草收尾
        return bool(state.get('project_synthesis_asked', False))

    return False


def _next_stage(current: str) -> str:
    """返回下一个阶段的枚举值字符串（按固定顺序往后走一格）"""
    order = [
        InterviewStage.WARMUP.value,
        InterviewStage.TECH_BASE.value,
        InterviewStage.PROJECT.value,
        InterviewStage.CLOSING.value,
        InterviewStage.FINISHED.value,
    ]
    try:
        idx = order.index(current)
        return order[idx + 1] if idx + 1 < len(order) else InterviewStage.FINISHED.value
    except ValueError:
        return InterviewStage.CLOSING.value


def _advance_stage(current_stage: str) -> dict:
    """构造「推进阶段」要写回 state 的字段"""
    next_stage = _next_stage(current_stage)
    logger.info('check_stage.advance', from_stage=current_stage, to_stage=next_stage)
    return {
        'current_stage': next_stage,
        'stage_turn_count': 0,
        'followup_count': 0,
        'current_question': None,
    }


async def check_stage_node(state: InterviewState) -> dict:
    """
    阶段推进节点（纯逻辑，不调 LLM）：判断当前阶段是否要推进 / 强制结束

    注意：本节点在 evaluate_answer 之前执行，看到的是「上一轮结束后」的计数。
    推进时会把 stage_turn_count 清零，随后 evaluate_answer 再 +1，
    因此「阶段第一轮」在生成回复时 stage_turn_count 恰好为 1。

    读取 state：
        current_stage / stage_turn_count / total_turn_count / max_turns / messages
        （TECH_BASE 还看 question_bank，PROJECT 还看 resume_projects/projects_asked）
    返回（写回 state）：
        推进时：{current_stage: 新阶段, stage_turn_count:0, followup_count:0, current_question:None}
        不推进：{}（空 dict，什么都不改）

    阶段推进条件：
        WARMUP → TECH_BASE: turns >= 1（学员完成自我介绍）
        TECH_BASE → PROJECT: 题库问完（或至少 6 轮且已问 8 题）
        PROJECT → CLOSING:   stage_turns >= 2 且项目全覆盖并补过综合题
        任意 → FINISHED(强制): total_turns >= max-2 或发送结束关键词
        CLOSING → FINISHED:  stage_turns >= 2
    """
    current_stage = state.get('current_stage') or InterviewStage.WARMUP.value
    stage_turns = state.get('stage_turn_count', 0)
    total_turns = state.get('total_turn_count', 0)
    max_turns = state.get('max_turns') or DEFAULT_MAX_TURNS
    messages = state.get('messages', [])

    # 已结束则不再处理（直接交给条件路由去生成报告）
    if current_stage == InterviewStage.FINISHED.value:
        return {}

    latest_student_msg = _get_last_student_answer(messages)

    # 强制结束：总轮数快到上限，或学员主动说要结束 → 直接跳 FINISHED（跳过 CLOSING）
    if total_turns >= max_turns - 2:
        logger.info('check_stage.forced_to_finished', reason='max_turns', total_turns=total_turns)
        return {'current_stage': InterviewStage.FINISHED.value}
    if any(kw in latest_student_msg for kw in FORCE_END_KEYWORDS):
        logger.info('check_stage.forced_to_finished', reason='keyword')
        return {'current_stage': InterviewStage.FINISHED.value}

    # CLOSING → FINISHED（反问环节满最低轮数就结束）
    if current_stage == InterviewStage.CLOSING.value:
        if stage_turns >= STAGE_MIN_TURNS[InterviewStage.CLOSING.value]:
            logger.info('check_stage.advance', from_stage='closing', to_stage='finished')
            return {'current_stage': InterviewStage.FINISHED.value}
        return {}

    # TECH_BASE：题库问完就提前推进，避免空题库/小题库空转多轮
    if (
            current_stage == InterviewStage.TECH_BASE.value
            and stage_turns >= 1
            and _tech_questions_exhausted(state)
    ):
        return _advance_stage(current_stage)

    stage_min = STAGE_MIN_TURNS.get(current_stage, 2)   # 至少问几轮才允许推进
    stage_max = STAGE_MAX_TURNS.get(current_stage, 10)  # 问满几轮就强制推进

    should_advance = (
            stage_turns >= stage_max
            or (stage_turns >= stage_min and _check_advance_condition(current_stage, state))
    )
    if should_advance:
        return _advance_stage(current_stage)

    return {}


# ──────────────────────────────────────────────────────────────
# 节点：回答质量评估
# ──────────────────────────────────────────────────────────────

async def evaluate_answer_node(state: InterviewState) -> dict:
    """
    评估学员上一轮回答质量（EXCELLENT / ADEQUATE / WEAK / NO_ANSWER）

    读取 state：
        total_turn_count / current_stage  判断是否跳过评估
        current_question                  无当前题（开场白/阶段过渡轮）时跳过，避免误评
        messages                          取学员最后一条回答 + 面试官最后一道问题
    返回（写回 state）：
        last_answer_quality  本轮质量标签（给 generate_response 决定追问/换题）
        total_turn_count / stage_turn_count  各 +1（轮次真实发生）

    首轮、热身阶段、以及「上一轮面试官没出题」的情况不评估，直接返回 ADEQUATE。
    """
    counters = _advance_turn_counters(state)
    total_turns = state.get('total_turn_count', 0)
    current_stage = state.get('current_stage') or InterviewStage.WARMUP.value
    messages = state.get('messages', [])
    current_q = state.get('current_question') or {}

    # 首轮 / 热身 / 没有待评估的题目：直接给中性标签，但计数照常 +1
    if total_turns == 0 or current_stage == InterviewStage.WARMUP.value or not current_q:
        return {'last_answer_quality': AnswerQuality.ADEQUATE.value, **counters}

    student_answer = _get_last_student_answer(messages)

    # 明确未作答：空回答，或短回答里直说"不知道/不清楚/没学过" → 直接 NO_ANSWER，省一次 LLM
    if _is_no_answer(student_answer):
        return {'last_answer_quality': AnswerQuality.NO_ANSWER.value, **counters}

    # 题干优先从面试官最后一条回复里截最后一个问句（追问时 current_question 里的内容会过时）
    question_text = (
            _extract_last_question(_get_last_interviewer_text(messages))
            or current_q.get('content')
            or '上一个问题'
    )
    answer_text = student_answer[:ANSWER_PREVIEW]

    # ── 第一步：Think Tool 推理分析（不约束格式，让大模型写判断依据）──
    reasoning_trace = ''
    try:
        think_prompt = EVALUATE_THINK_PROMPT.format(
            question=question_text,
            answer=answer_text,
        )
        think_llm = get_llm(AgentType.GENERAL)
        think_resp = await think_llm.ainvoke([HumanMessage(content=think_prompt)])
        reasoning_trace = _msg_text(think_resp).strip()
        logger.debug('evaluate_think.done', stage=current_stage)
    except Exception as e:
        logger.error(f'evaluate_think.failed | {e}')

    # ── 第二步：主评估，把第一步的推理结论注入 prompt 末尾 ───────
    think_context = f'\n\n【评估前分析】\n{reasoning_trace}' if reasoning_trace else ''
    prompt = EVALUATE_ANSWER_PROMPT.format(
        question=question_text,
        answer=answer_text,
    ) + think_context

    quality = AnswerQuality.ADEQUATE.value
    try:
        llm = get_llm(AgentType.GENERAL)
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        quality = _parse_quality(_msg_text(response))
    except Exception as e:
        logger.warning(f'evaluate_answer.failed | {e}')

    logger.info(
        'evaluate_answer.done',
        stage=current_stage,
        quality=quality,
        total_turns=counters['total_turn_count'],
    )

    return {'last_answer_quality': quality, **counters}


# ──────────────────────────────────────────────────────────────
# 节点：生成面试官回复
# ──────────────────────────────────────────────────────────────

def _build_system_with_summary(state: InterviewState) -> str:
    """构建包含历史摘要的 System Prompt（有摘要就追加，让面试官"记得"早前对话）"""
    position = state.get('target_position') or '软件工程师'
    system = SYSTEM_PROMPT.format(position=position)
    summary = state.get('existing_summary')
    if summary:
        system += f'\n\n【学员面试历史摘要】\n{summary}'
    return system


def _build_messages(
        system: str,
        history: list,
        current_prompt: str,
        window: int = 10,
) -> list:
    """
    构建发送给大模型的消息列表：
        [SystemMessage] + 滑动窗口历史（排除最后一条学员消息）+ current_prompt

    最后一条学员消息已由 evaluate_answer 处理，且 current_prompt 已涵盖，
    这里排除可避免同一段回答在上下文中重复出现。
    """
    result: list[BaseMessage] = [SystemMessage(content=system)]

    history_to_send = history
    if history_to_send and isinstance(history_to_send[-1], HumanMessage):
        history_to_send = history_to_send[:-1]

    for msg in trim_messages_to_window(history_to_send, window_size=window):
        # 只保留对话消息：跳过历史里的 System（避免重复），也过滤 Tool 等非对话消息
        if isinstance(msg, (HumanMessage, AIMessage)):
            result.append(msg)

    result.append(HumanMessage(content=current_prompt))
    return result


async def _respond_warmup(state: InterviewState) -> tuple[str, dict]:
    """破冰热身阶段：只生成欢迎开场白，邀请自我介绍（WARMUP 仅 1 轮）"""
    messages = state.get('messages', [])
    position = state.get('target_position') or '软件工程师'
    system = _build_system_with_summary(state)

    prompt = WARMUP_PROMPT['opening'].format(position=position)
    llm = get_llm(AgentType.INTERVIEW)
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=4))
    return _msg_text(response).strip(), {}


async def _respond_tech_base(state: InterviewState) -> tuple[str, dict]:
    """
    技术基础阶段：出题或追问

    读取 state：
        last_answer_quality  上轮质量（EXCELLENT 才追问）
        followup_count       当前题已追问次数（上限 2）
        current_question     当前题（None 表示要出新题）
        question_bank        题库（按 asked 标记选下一题）
        stage_turn_count     ==1 表示刚从 WARMUP 切来
        target_position      岗位
    返回 (回复文本, updates)，updates 可能含：
        question_bank（标记 asked）/ current_question / followup_count
    """
    messages = state.get('messages', [])
    quality = state.get('last_answer_quality') or AnswerQuality.ADEQUATE.value
    followup_count = state.get('followup_count', 0)
    current_q = state.get('current_question')
    bank = state.get('question_bank') or []
    stage_turns = state.get('stage_turn_count', 0)
    position = state.get('target_position') or '软件工程师'
    system = _build_system_with_summary(state)
    updates: dict = {}

    unasked = [q for q in bank if not q.get('asked', False)]

    # ── 路径1·特殊：刚从 WARMUP 推进而来（阶段第 1 轮，尚无 current_question）──
    if stage_turns == 1 and current_q is None:
        if not unasked:
            return '感谢你的自我介绍！技术基础题今天先不展开了，我们直接聊聊你的项目经历。', {}

        first_q = unasked[0]
        updates['question_bank'] = _mark_asked(bank, first_q)
        updates['current_question'] = first_q
        updates['followup_count'] = 0

        intro_text = _get_last_student_answer(messages)[:INTRO_PREVIEW]
        prompt = INTRO_EVAL_TECH_FIRST_PROMPT.format(
            intro=intro_text,
            position=position,
            first_question=first_q['content'],
        )

    else:
        # 只有回答 EXCELLENT 且没追问满 2 次才追问当前题
        should_followup = (
                current_q is not None
                and followup_count < MAX_FOLLOWUP_PER_QUESTION
                and quality == AnswerQuality.EXCELLENT.value
        )

        if should_followup:
            prompt = TECH_BASE_PROMPT['followup'].format(
                question=(current_q or {}).get('content', ''),
                answer=_get_last_student_answer(messages)[:ANSWER_PREVIEW],
                quality=quality,
                tech_stack=', '.join(_as_list((current_q or {}).get('tags'))),
            )
            updates['followup_count'] = followup_count + 1

        elif unasked:
            next_q = unasked[0]
            updates['question_bank'] = _mark_asked(bank, next_q)
            updates['current_question'] = next_q
            updates['followup_count'] = 0

            prompt = TECH_BASE_PROMPT['ask_with_feedback'].format(
                question=(current_q or {}).get('content', ''),
                answer=_get_last_student_answer(messages)[:ANSWER_PREVIEW],
                quality=quality,
                next_question=next_q['content'],
            )

        else:
            # 题库问完：交给 check_stage 在下一轮推进到项目阶段
            return (
                '好的，基础技术问题我们就聊到这里，接下来我想了解一下你的项目经历。',
                {'current_question': None},
            )

    llm = get_llm(AgentType.INTERVIEW)
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=8))
    return _msg_text(response).strip(), updates


async def _respond_project(state: InterviewState) -> tuple[str, dict]:
    """
    项目深挖阶段：基于简历项目针对性追问

    读取 state：
        last_answer_quality     上轮质量（EXCELLENT 或 ADEQUATE 都可追问，门槛比技术环节低）
        followup_count          当前项目已追问次数（上限 2）
        resume_projects         简历项目列表
        projects_asked          已深挖过的项目名
        current_question        当前正在深挖的项目（动态构造的 dict）
        target_position         岗位
    返回 (回复文本, updates)，updates 可能含：
        followup_count / current_question / projects_asked / project_synthesis_asked
    """
    messages = state.get('messages', [])
    quality = state.get('last_answer_quality') or AnswerQuality.ADEQUATE.value
    followup_count = state.get('followup_count', 0)
    # 再归一化一次：保证中途续跑（state 由外部恢复）时项目结构也带 name/tech_stack 等字段
    projects = _normalize_projects(state.get('resume_projects'))
    projects_asked = state.get('projects_asked') or []
    current_q = state.get('current_question')
    position = state.get('target_position') or '工程师'
    system = _build_system_with_summary(state)
    updates: dict = {}

    if projects:
        # 找下一个还没深挖过的项目
        next_project = next(
            (p for p in projects if p['name'] not in projects_asked),
            None,
        )

        # 项目环节追问门槛更低：EXCELLENT 或 ADEQUATE 均可追问
        should_followup = (
                current_q is not None
                and followup_count < MAX_FOLLOWUP_PER_QUESTION
                and quality in (AnswerQuality.EXCELLENT.value, AnswerQuality.ADEQUATE.value)
        )

        if should_followup:  # 路径1·追问当前项目
            prompt = PROJECT_PROMPT['followup_with_feedback'].format(
                project_name=(current_q or {}).get('project_name', ''),
                question=(current_q or {}).get('content', ''),
                answer=_get_last_student_answer(messages)[:ANSWER_PREVIEW],
                quality=quality,
                tech_stack=', '.join(_as_list((current_q or {}).get('tech_stack'))),
                question_num=followup_count + 1,
            )
            updates['followup_count'] = followup_count + 1

        elif next_project:  # 路径2·切到新项目，问第 1 问
            highlights_str = '\n'.join(
                f'- {h}' for h in next_project.get('highlights', [])
            ) or '（无量化数据）'

            prompt = PROJECT_PROMPT['new_project'].format(
                project_name=next_project['name'],
                project_role=next_project.get('role', '开发者'),
                tech_stack=', '.join(_as_list(next_project.get('tech_stack'))),
                highlights=highlights_str,
                description=str(next_project.get('description') or '')[:200],
            )
            updates['current_question'] = {
                'content': f'项目深挖（{next_project["name"]}）：项目背景与你的核心职责',
                'project_name': next_project['name'],
                'tech_stack': _as_list(next_project.get('tech_stack')),
            }
            updates['projects_asked'] = projects_asked + [next_project['name']]
            updates['followup_count'] = 0

        else:  # 路径3·所有项目都深挖完 → 综合题（只出一次，随后由 check_stage 推进）
            prompt = PROJECT_PROMPT['synthesis'].format(position=position)
            updates['project_synthesis_asked'] = True
            updates['current_question'] = None

    else:  # 路径4·无简历联动：基于学员自述出项目题（或架构设计题）
        prompt = PROJECT_PROMPT['no_resume'].format(
            position=position,
            answer=_get_last_student_answer(messages)[:400],
        )

    llm = get_llm(AgentType.INTERVIEW)
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=10))
    return _msg_text(response).strip(), updates


async def _respond_closing(state: InterviewState) -> tuple[str, dict]:
    """
    反问收尾阶段：开放学员提问

    读取 state：
        stage_turn_count  阶段第 1 轮发提问邀请，之后回应学员的具体问题
        messages          取学员的提问
        target_position   回应时带上岗位上下文
    返回 (回复文本, {})——本阶段不更新状态字段
    """
    messages = state.get('messages', [])
    stage_turns = state.get('stage_turn_count', 0)
    position = state.get('target_position') or '工程师'
    system = _build_system_with_summary(state)

    if stage_turns <= 1:  # 刚进 CLOSING：邀请学员提问
        prompt = CLOSING_PROMPT['opening']
    else:  # 学员已提问：回应其问题
        prompt = CLOSING_PROMPT['respond_question'].format(
            question=_get_last_student_answer(messages)[:300],
            position=position,
        )

    llm = get_llm(AgentType.INTERVIEW)
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=4))
    return _msg_text(response).strip(), {}


async def generate_response_node(state: InterviewState) -> dict:
    """
    分派主函数：根据当前阶段调用对应子函数生成面试官回应

    读取 state：
        current_stage    决定分派到哪个 _respond_*
        stage_turn_count 判断是否刚切换阶段（==1 → 插过渡语）
        messages         传给子函数 + 判断是否触发摘要
    返回（写回 state）：
        messages          面试官这一轮的回复（AIMessage）
        should_summarize  本轮是否要触发摘要压缩
        以及各 _respond_* 子函数返回的字段（如 current_question / projects_asked / followup_count）

    PROJECT 阶段刚切换时（stage_turns==1）插入静态过渡语；
    TECH_BASE 的过渡（介绍评价+第一题）由 _respond_tech_base 内部处理；
    CLOSING 的开场白本身已是过渡语，不再重复拼接。
    """
    current_stage = state.get('current_stage') or InterviewStage.WARMUP.value
    stage_turns = state.get('stage_turn_count', 0)
    messages = state.get('messages', [])

    transition_prefix = ''
    if stage_turns == 1 and current_stage == InterviewStage.PROJECT.value:
        transition_prefix = STAGE_TRANSITION_PROMPTS.get(current_stage, '')

    if current_stage == InterviewStage.WARMUP.value:
        response_text, updates = await _respond_warmup(state)
    elif current_stage == InterviewStage.TECH_BASE.value:
        response_text, updates = await _respond_tech_base(state)
    elif current_stage == InterviewStage.PROJECT.value:
        response_text, updates = await _respond_project(state)
    elif current_stage == InterviewStage.CLOSING.value:
        response_text, updates = await _respond_closing(state)
    else:  # FINISHED 等：兜底文案（正常情况下由条件路由去生成报告，不会走到这里）
        response_text = '感谢您参加本次模拟面试，请稍等，正在生成评估报告...'
        updates = {}

    if transition_prefix:
        response_text = f'{transition_prefix}\n\n{response_text}'

    ai_message = AIMessage(content=response_text)
    updates['messages'] = [ai_message]
    # 用「包含本轮回复」的完整消息列表判断是否需要压缩摘要
    updates['should_summarize'] = should_trigger_summary(messages + [ai_message])

    logger.info(
        'generate_response.done',
        stage=current_stage,
        response_length=len(response_text),
    )

    return updates


# ──────────────────────────────────────────────────────────────
# 节点：报告生成 & 落库
# ──────────────────────────────────────────────────────────────

async def generate_report_node(state: InterviewState) -> dict:
    """
    基于完整对话记录和历史摘要，生成五维度结构化评估报告

    读取 state：
        messages           完整对话（取最近 40 条格式化）
        existing_summary   历史摘要（早期对话压缩，作全局视角）
        target_position    岗位
        total_turn_count   总轮数（写进 Prompt 和 structured_output）
        session_id         写进 structured_output
    返回（写回 state）：
        report             五维度报告 dict（给 save_report 存库）
        messages           面试结束通知（AIMessage）
        fallback_used      两次生成均失败时为 True
        structured_output  给 API 层直接读的摘要数据
    """
    messages = state.get('messages', [])
    summary = state.get('existing_summary') or ''
    position = state.get('target_position') or '软件工程师'
    total_turns = state.get('total_turn_count', 0)

    # 取最近 40 条对话，只保留学员/面试官消息，格式化成文本
    recent_messages = [
        msg for msg in messages[-40:]
        if isinstance(msg, (HumanMessage, AIMessage))
    ]
    conversation_text = '\n'.join(
        f"{'面试官' if isinstance(m, AIMessage) else '学员'}：{_msg_text(m)}"
        for m in recent_messages
    )
    # 从尾部截断：保留最近的内容，而不是丢掉刚刚发生的对话
    conversation_text = conversation_text[-REPORT_CONVERSATION_PREVIEW:]

    prompt = GENERATE_REPORT_PROMPT.format(
        position=position,
        history_summary=summary or '（无历史摘要）',
        conversation=conversation_text,
        total_turns=total_turns,
    )

    structured_llm = get_structured_llm(AgentType.INTERVIEW, InterviewReport)

    report_dict = None
    for attempt in range(2):  # function_calling 偶发返回 None → 判空+重试
        try:
            result: InterviewReport = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT.format(position=position)),
                HumanMessage(content=prompt),
            ])
            if result is None:
                raise ValueError('structured output returned None')
            report_dict = result.model_dump()
            break
        except Exception as e:
            logger.warning('generate_report.retry', attempt=attempt + 1, error=str(e))
            if attempt == 0:
                await asyncio.sleep(1)

    fallback_used = report_dict is None
    if fallback_used:  # 两次均失败 → 硬编码保守报告
        report_dict = {
            'dimensions': [],
            'overall_score': 60,  # 保守默认分，提示报告生成有误
            'strengths': ['参与了完整的模拟面试流程'],
            'improvements': ['建议深化技术基础知识', '加强项目经历的量化描述'],
            'overall_comment': '感谢参加本次模拟面试，请参考各维度建议持续提升',
            'recommended_topics': [],
            'next_step_advice': '建议针对薄弱点系统复习，1-2周后再次模拟面试',
        }

    overall_score = report_dict.get('overall_score', 0)
    closing_message = (
        f'好的，本次模拟面试到这里就结束了，感谢你的参与！\n\n'
        f'下面是你的整体表现总结：\n\n'
        f'**综合评分：{overall_score} / 100**\n\n'
        f'详细的各维度分析和改进建议可以在面试记录中查看'
    )

    logger.info(
        'generate_report.done',
        overall_score=overall_score,
        dimensions=len(report_dict.get('dimensions', [])),
        fallback_used=fallback_used,
    )

    return {
        'report': report_dict,  # 给 save_report 存库
        'messages': [AIMessage(content=closing_message)],  # 结束通知（追加进 messages）
        'fallback_used': fallback_used,
        'structured_output': {  # 给 API 层直接读的摘要
            'session_id': state.get('session_id'),
            'report': report_dict,
            'total_turns': total_turns,
            'fallback_used': fallback_used,
        },
    }


async def save_report_node(state: InterviewState) -> dict:
    """
    将 InterviewReport 写入 interview_sessions，更新 status=finished

    用 UPSERT 而不是纯 UPDATE：即使 API 层还没插入会话行（或插入失败），
    报告也不会丢；已存在则覆盖报告字段。

    读取 state：
        student_id / session_id / tenant_id  定位会话行
        report                               生成的报告 dict
    返回：{}（不改 state，只落库）
    """
    student_id = state.get('student_id')
    session_id = state.get('session_id')
    tenant_id = str(state.get('tenant_id') or config.default_tenant_id).strip()
    report = state.get('report') or {}

    if not student_id or not session_id:
        logger.error('save_report.missing_ids')
        return {}

    thread_id = generate_thread_id(student_id, session_id, tenant_id)

    async with async_session_factory() as session:
        try:
            await session.execute(
                text("""
                    INSERT INTO interview_sessions
                        (id, tenant_id, student_id, session_id, thread_id,
                         target_position, resume_review_id, report, overall_score,
                         summary, status, finished_at, updated_at)
                    VALUES
                        (:id, :tenant_id, :student_id, :session_id, :thread_id,
                         :target_position, :resume_review_id, :report, :overall_score,
                         :summary, 'finished', NOW(), NOW())
                    ON CONFLICT (thread_id) DO UPDATE
                        SET report        = EXCLUDED.report,
                            overall_score = EXCLUDED.overall_score,
                            status        = 'finished',
                            finished_at   = NOW(),
                            updated_at    = NOW()
                """),
                {
                    'id': str(uuid.uuid4()),
                    'tenant_id': tenant_id,
                    'student_id': student_id,
                    'session_id': session_id,
                    'thread_id': thread_id,
                    'target_position': state.get('target_position') or '',
                    'resume_review_id': state.get('resume_review_id'),
                    'report': json.dumps(report, ensure_ascii=False),  # dict→JSON 字符串（中文不转义）
                    'overall_score': report.get('overall_score', 0),
                    'summary': state.get('existing_summary'),
                },
            )
            await session.commit()
            logger.info('save_report.done', thread_id=thread_id)
        except Exception as e:  # 失败回滚 + 记日志（不抛，不阻断流程）
            await session.rollback()
            logger.error('save_report.db_failed', error=str(e))

    return {}


async def save_memory_node(state: InterviewState) -> dict:
    """
    按需触发摘要压缩，将最新摘要 UPSERT 到 interview_sessions

    读取 state：
        messages / student_id / session_id / tenant_id / target_position / resume_review_id
        existing_summary   现有摘要（压缩时与之合并）
        should_summarize   是否触发压缩
    返回：{}（不改 state，只落库）

    ON CONFLICT (thread_id) 需要表上有 UNIQUE(thread_id) 约束
    """
    messages = state.get('messages', [])
    student_id = state.get('student_id')
    session_id = state.get('session_id')
    tenant_id = str(state.get('tenant_id') or config.default_tenant_id).strip()
    if not student_id or not session_id:
        logger.warning('save_memory.missing_ids')
        return {}

    thread_id = generate_thread_id(student_id, session_id, tenant_id)
    summary = state.get('existing_summary')

    # 按需压缩：should_summarize 为 True 时调大模型把对话压成新摘要
    if state.get('should_summarize', False):
        try:
            summary = await compress_to_summary(messages, summary)  # 与旧摘要合并压缩
        except Exception as e:
            logger.warning('save_memory.compress_failed', error=str(e))

    is_finished = state.get('current_stage') == InterviewStage.FINISHED.value

    async with async_session_factory() as session:
        try:
            await session.execute(
                text("""
                    INSERT INTO interview_sessions
                        (id, tenant_id, student_id, session_id, thread_id,
                         target_position, resume_review_id, summary, status)
                    VALUES
                        (:id, :tenant_id, :student_id, :session_id, :thread_id,
                         :target_position, :resume_review_id, :summary, :status)
                    ON CONFLICT (thread_id) DO UPDATE
                        SET summary    = COALESCE(EXCLUDED.summary, interview_sessions.summary),
                            updated_at = NOW()
                """),
                {
                    'id': str(uuid.uuid4()),
                    'tenant_id': tenant_id,
                    'student_id': student_id,
                    'session_id': session_id,
                    'thread_id': thread_id,
                    'target_position': state.get('target_position') or '',
                    'resume_review_id': state.get('resume_review_id'),
                    'summary': summary,
                    'status': 'finished' if is_finished else 'in_progress',
                },
            )
            await session.commit()
        except Exception as e:  # 失败回滚 + 记日志
            await session.rollback()
            logger.warning('save_memory.db_failed', error=str(e))

    return {}
