"""
graph - 简历评审工作流

Author: alex august
Version: 0.0.1
"""
import sys
from pathlib import Path

# 直接运行脚本时（python app/modules/cv_analyser_generator/graph.py），
# 把项目根目录加入 sys.path，保证 app 包可以被导入
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from langgraph.graph import END, START, StateGraph

from app.modules.cv_analyser_generator.nodes import (
    diagnose_issues_node,
    download_pdf_node,
    extract_structured_node,
    extract_text_node,
    generate_summary_node,
    run_six_dimensions_node,
    save_results_node,
    upload_to_minio_node,
)
from app.modules.cv_analyser_generator.state import ResumeState


def build_resume_graph():
    """构建并编译简历审查 Agent 的状态图"""
    builder = StateGraph(ResumeState)  # type: ignore

    builder.add_node('upload_to_minio',    upload_to_minio_node)     # type: ignore
    builder.add_node('download_pdf',       download_pdf_node)        # type: ignore
    builder.add_node('extract_text',       extract_text_node)        # type: ignore
    builder.add_node('extract_structured', extract_structured_node)  # type: ignore
    builder.add_node('run_six_dimensions', run_six_dimensions_node)  # type: ignore
    builder.add_node('diagnose_issues',    diagnose_issues_node)     # type: ignore
    builder.add_node('generate_summary',   generate_summary_node)    # type: ignore
    builder.add_node('save_results',       save_results_node)        # type: ignore

    builder.add_edge(START,                 'upload_to_minio')
    builder.add_edge('upload_to_minio',     'download_pdf')
    builder.add_edge('download_pdf',        'extract_text')
    builder.add_edge('extract_text',        'extract_structured')
    builder.add_edge('extract_structured',  'run_six_dimensions')
    builder.add_edge('run_six_dimensions',  'diagnose_issues')
    builder.add_edge('diagnose_issues',     'generate_summary')
    builder.add_edge('generate_summary',    'save_results')
    builder.add_edge('save_results',        END)

    return builder.compile()


if __name__ == '__main__':
    graph = build_resume_graph()

    # 获得 Mermaid 代码
    print(graph.get_graph().draw_mermaid())

    # 绘制 PNG 工作流图（需要 graphviz / pygraphviz，缺失时不影响查看 Mermaid）
    try:
        graph.get_graph().draw_png('graph.png')
    except Exception as exc:  # noqa: BLE001 - 绘图是可选能力，失败不影响主流程
        print(f'绘制 PNG 失败（可忽略）：{exc}')

    print('节点列表：', list(graph.nodes.keys()))
