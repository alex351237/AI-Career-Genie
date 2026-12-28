"""
graph - 模拟面试工作流

Author: alex august
Date    :2026/11/27 18:59
describe:
"""
import sys
from pathlib import Path

# 直接运行脚本时（python app/modules/interview/graph.py），
# 把项目根目录加入 sys.path，保证 app 包可以被导入
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from langgraph.graph import END, START, StateGraph

from app.core.llm.config import AgentType
from app.core.memory import get_memory_saver
from app.modules.interview.nodes import (
    check_stage_node,
    evaluate_answer_node,
    generate_report_node,
    generate_response_node,
    load_context_node,
    save_memory_node,
    save_report_node,
)
from app.modules.interview.state import InterviewStage, InterviewState


def _route_after_check_stage(state: InterviewState) -> str:
    """
    check_stage 后的条件路由：
        - 已进入 FINISHED → 生成评估报告路径
        - 其他阶段 → 正常对话路径
    """
    if state.get('current_stage') == InterviewStage.FINISHED.value:
        return 'generate_report'
    return 'evaluate_answer'


def build_interview_graph():
    """
    构建并编译模拟面试 Agent 的 LangGraph 状态图。

    执行顺序要点：check_stage 在 evaluate_answer 之前，
    由 check_stage 决定本轮属于「上一阶段收尾」还是「新阶段第一轮」，
    随后 evaluate_answer 再推进轮次计数。

    图拓扑：
        START → load_context → check_stage
                                   ├─(finished)→ generate_report → save_report → save_memory → END
                                   └─(else)    → evaluate_answer → generate_response → save_memory → END
    """
    builder = StateGraph(InterviewState)  # type: ignore

    # 注册节点
    builder.add_node('load_context',      load_context_node)       # type: ignore
    builder.add_node('check_stage',       check_stage_node)        # type: ignore
    builder.add_node('evaluate_answer',   evaluate_answer_node)    # type: ignore
    builder.add_node('generate_response', generate_response_node)  # type: ignore
    builder.add_node('generate_report',   generate_report_node)    # type: ignore
    builder.add_node('save_report',       save_report_node)        # type: ignore
    builder.add_node('save_memory',       save_memory_node)        # type: ignore

    # 固定边
    builder.add_edge(START,               'load_context')
    builder.add_edge('load_context',      'check_stage')

    # 条件分支
    builder.add_conditional_edges(
        'check_stage',
        _route_after_check_stage,
        {
            'generate_report': 'generate_report',
            'evaluate_answer': 'evaluate_answer',
        },
    )

    # 正常对话路径
    builder.add_edge('evaluate_answer',   'generate_response')
    builder.add_edge('generate_response', 'save_memory')

    # 报告生成路径
    builder.add_edge('generate_report',   'save_report')
    builder.add_edge('save_report',       'save_memory')

    builder.add_edge('save_memory',       END)

    # 有 checkpointer：多轮对话需要状态跨请求持久化
    checkpointer = get_memory_saver(AgentType.INTERVIEW)
    return builder.compile(checkpointer=checkpointer)


if __name__ == '__main__':
    graph = build_interview_graph()

    # 获得 Mermaid 代码
    print(graph.get_graph().draw_mermaid())

    # 绘制 PNG 工作流图（需要 graphviz / pygraphviz，缺失时不影响查看 Mermaid）
    try:
        graph.get_graph().draw_png('graph.png')
    except Exception as exc:  # noqa: BLE001 - 绘图是可选能力，失败不影响主流程
        print(f'绘制 PNG 失败（可忽略）：{exc}')

    print('节点列表：', list(graph.nodes.keys()))
