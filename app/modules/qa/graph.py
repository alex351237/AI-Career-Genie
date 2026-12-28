"""
graph - 知识问答工作流

Author: alex august
Version: 0.0.1
"""
from langgraph.graph import END, START, StateGraph

from app.modules.qa.nodes import *
from app.core.memory import get_memory_saver


def _route_by_query_type(state: QAState) -> str:
    """classify_query 之后的路由：根据 query_type 和 enable_web_search 分流"""
    qt = state.get('query_type', 'PRECISE').upper()
    if qt == 'GENERAL' and state.get('enable_web_search', False):
        return 'GENERAL_WEB'
    return qt


def _route_by_confidence(state: QAState) -> str:
    """retrieve 之后的路由：根据置信度和联网开关分流"""
    if state.get('is_high_confidence', False):
        return 'high'
    if state.get('enable_web_search', False):
        return 'low_web'
    return 'low_direct'


def _route_after_web_search(state: QAState) -> str:
    """web_search 节点被两条路径共用，走完搜索后需要区分去向"""
    if state.get('query_type', '').upper() == 'GENERAL':
        return 'generate_general'
    return 'generate_direct'


def build_qa_graph(checkpointer=None):
    """构建知识问答工作流，可注入 PostgreSQL 等持久化 Checkpointer。"""
    builder = StateGraph(QAState)  # type: ignore

    builder.add_node('classify_query',       classify_query_node)       # type: ignore
    builder.add_node('hyde_generate',        hyde_generate_node)        # type: ignore
    builder.add_node('multi_query_rewrite',  multi_query_rewrite_node)  # type: ignore
    builder.add_node('retrieve',             retrieve_node)             # type: ignore
    builder.add_node('generate_rag',         generate_rag_node)         # type: ignore
    builder.add_node('web_search',           web_search_node)           # type: ignore
    builder.add_node('generate_direct',      generate_direct_node)      # type: ignore
    builder.add_node('generate_general',     generate_general_node)     # type: ignore
    builder.add_node('enqueue_pending',      enqueue_pending_node)      # type: ignore
    builder.add_node('save_memory',          save_memory_node)          # type: ignore

    builder.add_edge(START, 'classify_query')

    builder.add_conditional_edges(
        'classify_query',
        _route_by_query_type,
        {
            'GENERAL':     'generate_general',
            'GENERAL_WEB': 'web_search',
            'PRECISE':     'retrieve',
            'VAGUE':       'hyde_generate',
            'BROAD':       'multi_query_rewrite',
        },
    )

    builder.add_edge('hyde_generate',       'retrieve')
    builder.add_edge('multi_query_rewrite', 'retrieve')

    builder.add_conditional_edges(
        'retrieve',
        _route_by_confidence,
        {
            'high':       'generate_rag',
            'low_web':    'web_search',
            'low_direct': 'generate_direct',
        },
    )

    builder.add_conditional_edges(
        'web_search',
        _route_after_web_search,
        {
            'generate_general': 'generate_general',
            'generate_direct':  'generate_direct',
        },
    )

    builder.add_edge('generate_rag',     'save_memory')
    builder.add_edge('generate_general', 'save_memory')
    builder.add_edge('generate_direct',  'enqueue_pending')
    builder.add_edge('enqueue_pending',  'save_memory')
    builder.add_edge('save_memory',      END)

    if checkpointer is None:
        checkpointer = get_memory_saver(AgentType.QA)
    return builder.compile(checkpointer=checkpointer)


if __name__ == '__main__':
    graph = build_qa_graph()
    print(graph.get_graph().draw_mermaid())
    print(f'节点列表: {list(graph.nodes.keys())}')
