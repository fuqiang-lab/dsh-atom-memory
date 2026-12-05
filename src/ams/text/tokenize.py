"""本地分词与关键词抽取。

裁决（B3）：中文无词形还原，用本地 jieba 分词，旁路 LLM 不参与分词；
分词结果保留原词形写入 ``text_lemmatized``，供 BM25 路使用（§7.1）。
项目级自定义词典路径：``{project}/.agents/dict.txt``，启动时加载。
"""

from __future__ import annotations

import threading
import warnings
from pathlib import Path
from typing import Iterable

# 泛称代词 / 角色词不得成为检索信号（§4.5.1 明确排除清单）。
STOPWORDS: frozenset[str] = frozenset(
    """
    的 了 和 与 及 或 而 并 但 也 就 都 还 又 很 太 更 最 是 在 有 无 不 没 要 会 能 可以 应该
    我 你 他 她 它 我们 你们 他们 咱们 自己 用户 系统 agent Agent 助手 客户 大家 有人
    这 那 这个 那个 这些 那些 什么 怎么 如何 为什么 因为 所以 如果 那么 然后 于是 其实
    一个 一些 一种 一下 这样 那样 时候 什么 吗 呢 吧 啊 呀 哦 嗯
    """.split()
)

# 实词词性前缀：名词 / 动词 / 形容词（组 D 裁决 D4）。
_CONTENT_POS_PREFIXES = ("n", "v", "a")

_init_lock = threading.Lock()
_initialized = False
_custom_dicts: set[str] = set()


def _ensure_jieba():
    global _initialized
    with _init_lock:
        if _initialized:
            import jieba  # noqa: PLC0415
            import jieba.posseg  # noqa: F401, PLC0415  # 词性标注需要显式导入子模块

            return jieba
        with warnings.catch_warnings():
            # jieba 0.42 在导入时触发 pkg_resources 弃用告警，与调用方无关。
            warnings.simplefilter("ignore")
            import jieba  # noqa: PLC0415
            import jieba.posseg  # noqa: F401, PLC0415

        jieba.setLogLevel(60)  # 关闭“Building prefix dict”等日志
        _initialized = True
        return jieba


def prime(custom_dicts: Iterable[str | Path] = ()) -> None:
    """预加载词典（主词典 + 项目级自定义词典），避免首次检索时的构建抖动。"""
    jieba = _ensure_jieba()
    for path in custom_dicts:
        resolved = str(Path(path).expanduser())
        if resolved in _custom_dicts:
            continue
        if not Path(resolved).is_file():
            continue  # 词典缺失不阻塞启动：自定义词典是可选输入
        jieba.load_userdict(resolved)
        _custom_dicts.add(resolved)
    jieba.initialize()


def tokens(text: str) -> list[str]:
    """分词 + 停用词过滤 + 丢弃纯标点。"""
    if not text:
        return []
    jieba = _ensure_jieba()
    result: list[str] = []
    for token in jieba.lcut(text):
        stripped = token.strip()
        if not stripped or stripped in STOPWORDS:
            continue
        if not any(char.isalnum() or "\u4e00" <= char <= "\u9fff" for char in stripped):
            continue
        result.append(stripped)
    return result


def lemmatize(text: str) -> str:
    """生成 ``text_lemmatized``：空格分隔的词序列，供 BM25 使用。"""
    return " ".join(tokens(text))


def keywords(text: str, *, min_length: int = 2) -> list[str]:
    """抽取规则路 tags 匹配用的关键词（组 D 裁决 D4）。

    只取实词（名词/动词/形容词），与查询侧的 ``Q_ents`` 不等价：
    ``Q_ents`` 只服务实体路，关键词只服务项目规则路的 tags 交集。
    """
    if not text:
        return []
    jieba = _ensure_jieba()
    seen: set[str] = set()
    result: list[str] = []
    for token, flag in jieba.posseg.cut(text):
        word = token.strip()
        if not word or word in STOPWORDS or len(word) < min_length:
            continue
        if not flag.startswith(_CONTENT_POS_PREFIXES):
            continue
        if word in seen:
            continue
        seen.add(word)
        result.append(word)
    return result
