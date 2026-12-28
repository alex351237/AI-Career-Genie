"""FAQ 中文分词与术语规范化。"""

import logging
import re

import jieba

from app.config import config

jieba.setLogLevel(logging.WARNING)

# 外部停用词表是可选资源；缺少文件时使用内置基础集合，不让模块导入失败。
_DEFAULT_STOP_WORDS = {
    '的', '了', '和', '与', '或', '是', '在', '有', '我', '你', '他', '她', '它',
    '我们', '你们', '他们', '这', '那', '这个', '那个', '一下', '一个', '请', '请问',
    '吗', '呢', '啊', '呀', '吧', '怎么', '如何', '什么', '哪些', '是否', '可以',
}
_TERMINOLOGY = {
    'postgres': 'postgresql',
    'postgresql数据库': 'postgresql',
    'aiagent': 'ai agent',
    '大语言模型': 'llm',
}


def _load_stop_words() -> set[str]:
    path = config.stop_words_file
    if not path.is_file():
        return _DEFAULT_STOP_WORDS
    try:
        return _DEFAULT_STOP_WORDS | {
            line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()
        }
    except OSError:
        return _DEFAULT_STOP_WORDS


STOP_WORDS = _load_stop_words()


def _normalize_terminology(word: str) -> str:
    normalized = word.strip().lower()
    return _TERMINOLOGY.get(normalized, normalized)


def preprocess_text(text: str) -> list[str]:
    """分词、统一英文大小写和常见术语，并过滤停用词及纯标点。"""
    if not isinstance(text, str) or not text.strip():
        return []
    words = jieba.lcut(text.strip())
    return [
        normalized
        for word in words
        if (normalized := _normalize_terminology(word))
        and normalized not in STOP_WORDS
        and re.search(r'[\w一-鿿]', normalized, flags=re.UNICODE)
    ]
