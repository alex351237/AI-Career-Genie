"""
seed_data - 添加测试数据

Author: alex august
Version: 0.0.1
"""
import asyncio
import json

import uuid6
from sqlalchemy import text

from app.config import config as settings
from app.dependencies import async_session_factory

EXAM_ID = '01a1a697-4c9d-7a12-91f5-f9cf23c933b4'

Q = {
    1: str(uuid6.uuid7()),
    2: str(uuid6.uuid7()),
    3: str(uuid6.uuid7()),
    4: str(uuid6.uuid7()),
    5: str(uuid6.uuid7()),
}

QUESTIONS = [
    (
        1,                # 题目编号（no）
        'single_choice',  # 题目类型（type）
        '下列关于 Java 中 final 关键字的说法，正确的是（ ）\n'
        'A. final 修饰的变量不能重新赋值\n'
        'B. final 修饰的方法可以被重写\n'
        'C. final 修饰的类可以被继承\n'
        'D. 以上都不对',   # 题目内容（content）
        'A',             # 正确答案（correct_answer）
        5,               # 分数（score）
        'Java Basic'     # 知识标签（knowledge_ta）
    ),
    (
        2,
        'multi_choice',
        '下列关于 Java 集合的说法正确的是（多选）\n'
        'A. ArrayList 底层是数组\n'
        'B. LinkedList 支持随机访问\n'
        'C. HashMap 允许 null key\n'
        'D. HashSet 不允许重复元素',
        'ACD',
        6,
        'Java Collections'
    ),
    (
        3,
        'judge',
        '判断：Java 中 int 类型的成员变量默认值是 0。',
        '正确',
        4,
        'Java Basic'
    ),
    (
        4,
        'short_answer',
        '请解释 Spring IOC 的概念及其核心作用。',
        '',
        10,
        'Spring IOC'
    ),
    (
        5,
        'code',
        '编写一个递归函数，计算斐波那契数列第 N 项的值（fib(0)=0, fib(1)=1）。',
        json.dumps(
            [
                {'input': '10', 'expected_output': '55'},
                {'input': '1', 'expected_output': '1'}
            ],
            ensure_ascii=False
        ),
        10,
        'Recursion'
    ),
]

SCORING_POINTS = [
    ('正确说明 IOC 是「控制反转/依赖注入」的设计思想', 4),
    ('说明对象的创建与依赖管理交给 Spring 容器统一负责', 3),
    ('说明 IOC 的作用：降低耦合、便于测试与维护', 3),
]


async def main():
    async with async_session_factory() as session:
        # 不硬编码教师 UUID：从当前数据库查找教师/管理员作为创建人，避免外键约束失败。
        creator_row = (
            await session.execute(
                text(
                    "SELECT id FROM users WHERE role = 'teacher' AND tenant_id = :tenant "
                    "ORDER BY created_at LIMIT 1"
                ),
                {'tenant': settings.default_tenant_id},
            )
        ).fetchone()
        creator_id = str(creator_row[0]) if creator_row else None

        async with session.begin():
            await session.execute(
                text('DELETE FROM exams WHERE id = :id'),
                {'id': EXAM_ID}
            )

            await session.execute(
                text(
                    """
                    INSERT INTO exams 
                        (id, tenant_id, title, description, created_by, is_active)
                    VALUES 
                        (:id, :tenant, :title, :desc, :creator, TRUE)
                    """
                ),
                {
                    'id': EXAM_ID,
                    'tenant': settings.default_tenant_id,
                    'title': 'Java 基础测试卷（第6章批改标准卷）',
                    'desc': '覆盖单选/多选/判断/简答/代码五种题型，总分 35',
                    'creator': creator_id
                },
            )

            for no, qtype, content, correct, score, tag in QUESTIONS:
                await session.execute(
                    text(
                        """
                        INSERT INTO questions
                            (id, tenant_id, exam_id, question_no, question_type, content, correct_answer, score, knowledge_tag)
                        VALUES 
                            (:id, :tenant, :exam_id, :no, :qtype, :content, :correct, :score, :tag)
                        """
                    ),
                    {
                        'id': Q[no],
                        'tenant': settings.default_tenant_id,
                        'exam_id': EXAM_ID,
                        'no': no,
                        'qtype': qtype,
                        'content': content,
                        'correct': correct,
                        'score': score,
                        'tag': tag,
                    },
                )

            for desc, pts in SCORING_POINTS:
                await session.execute(
                    text(
                        """
                        INSERT INTO scoring_points 
                            (id, question_id, point_desc, point_score, is_active)
                        VALUES 
                            (:id, :qid, :desc, :pts, TRUE)
                        """
                    ),
                    {
                        'id': str(uuid6.uuid7()),
                        'qid': Q[4],
                        'desc': desc,
                        'pts': pts
                    },
                )

        total_points = (
            await session.execute(
                text('SELECT SUM(score) FROM questions WHERE exam_id = :id'),
                {'id': EXAM_ID}
            )
        ).scalar()
        questions_cnt = (
            await session.execute(
                text('SELECT COUNT(*) FROM questions WHERE exam_id = :id'),
                {'id': EXAM_ID}
            )
        ).scalar()
        scoring_points_cnt = (
            await session.execute(
                text('SELECT COUNT(*) FROM scoring_points WHERE question_id = :qid'),
                {'qid': Q[4]}
            )
        ).scalar()

    print(f'✅ 已写入标准卷：exam_id={EXAM_ID}')
    print(f'题目 {questions_cnt} 道 | 总分 {total_points} | 简答题得分点 {scoring_points_cnt} 个')


if __name__ == '__main__':
    asyncio.run(main())
