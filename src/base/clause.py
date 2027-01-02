# -*- coding: utf-8 -*-
"""句内小句切分：一句话里常有多个动作、也可能只有前半句在"说"。

为什么需要它（难例集量出来的）
------------------------------
- 「一句多事件 0%」：`张三骂了李四，又打了李四。` 原来只产 1 个事件，
  因为抽取单位是**整句**。
- 「转述 33%」：`张三说李四偷了钱。` 整句被当成 asserted，把传闻当了事实。
- 「条件」里的后半句：`如果张三救了李四，李四就能活下来。` 后半句不是已发生。

做法：纯规则切分，不做句法分析
----------------------------
1. 在 `，、；：` 后切（标点归前一小句）；
2. 在**引语框架**（说/道/问/答/告诉/讲/喊/叫/写道 + 可选冒号）后切一刀，
   但动词后面紧跟 `的/得/地/过/着/了/话/人` 时不切（那是"他说的话"，不是引语）；
3. 每条小句带上两个标记：
   - ``quoted``：它是不是某个引语动词的内容（是 → 转述内容）；
   - ``conditional``：它是否处在条件分句的辖域内（条件句里的后半句也算条件）。

刻意**不**做的事：不判主谓宾、不还原零主语、不处理引语嵌套。切不干净时宁可
少切（保持整句），也不要切出半截小句去产生假事件。
"""
from __future__ import annotations

from dataclasses import dataclass

# 小句分隔标点（，、；：），标点归前一小句
_CLAUSE_PUNCT = "，,、；;：:"

# 引语框架动词（按长度降序匹配，避免「告诉」被「告」抢先）。
# 只收**引入一段内容**的动词：`骂/喊/叫/嘱咐` 后面常直接跟宾语
# （「张三骂了李四」），切开会切出「张三骂」这种半截小句，所以不收。
_REPORT_VERBS = ("告诉", "说道", "写道", "问道", "答道", "说", "道", "问", "答", "讲")

# 引语动词后面跟这些字时，它不是"开口说话"，不切（他说的话 / 说了 / 说着 / 说过了）
_NOT_QUOTING = set("的得地过着话人过完")

# 本身就是别的词的「动词+字」组合：答应 / 讲话 / 说服… 不能当引语框架切。
_NON_FRAME_WORDS = (
    "答应", "答复", "答话", "答卷", "答题", "答案", "回答",
    "讲话", "讲述", "讲课", "讲解", "讲理",
    "说书", "说笑", "说理", "说服", "说法", "说明",
    "问道", "问好", "问题", "问话",
)

# 条件标记（句子前面出现就要把辖域延伸到句末）
_CONDITIONAL_MARKS = ("如果", "要是", "倘若", "假如", "假使", "万一", "如若", "一旦", "若")


@dataclass(frozen=True)
class Clause:
    """一条小句及其在原文里的位置。"""

    span: tuple[int, int]
    text: str
    quoted: bool = False        # 是引语动词的内容（→ 转述）
    conditional: bool = False   # 处于条件辖域内


def _report_verb_at(text: str, index: int):
    """``text[index]`` 开始处如果是引语动词，返回它的结束位置；否则 None。"""
    if any(text.startswith(word, index) for word in _NON_FRAME_WORDS):
        return None
    for verb in _REPORT_VERBS:
        if not text.startswith(verb, index):
            continue
        after = text[index + len(verb):index + len(verb) + 1]
        if after and after in _NOT_QUOTING:
            return None
        # 「说」后面必须还有内容（引语），否则「他说」这种半句不切
        rest = text[index + len(verb):].lstrip("，,：: ")
        if not rest:
            return None
        return index + len(verb)
    return None


def split_clauses(text: str) -> list[Clause]:
    """把一段（通常是一句）切成小句，并标出「引语内容」与「条件辖域」。"""
    if not text:
        return []

    # 先切分点集合：标点之后、引语动词之后
    cuts: set[int] = set()
    sentence_conditional = any(mark in text for mark in _CONDITIONAL_MARKS)
    quoted_starts: set[int] = set()

    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if ch in _CLAUSE_PUNCT:
            # 标点归前一小句：在标点之后切
            cuts.add(index + 1)
            index += 1
            continue
        end = _report_verb_at(text, index)
        if end is not None:
            # 引语动词之后切；冒号/逗号一起归前一小句
            cut = end
            while cut < length and text[cut] in "，,：: ":
                cut += 1
            cuts.add(cut)
            quoted_starts.add(cut)
            index = cut
            continue
        index += 1

    bounds = [0] + sorted(c for c in cuts if 0 < c < length) + [length]
    clauses: list[Clause] = []
    for start, end in zip(bounds, bounds[1:]):
        raw = text[start:end]
        # 去掉纯空白/纯标点的小句（切分残留）
        if not raw.strip(" \t，,、；;：:。！？…—\"“”「」"):
            continue
        clauses.append(Clause(
            span=(start, end),
            text=raw,
            quoted=start in quoted_starts,
            conditional=sentence_conditional,
        ))
    return clauses
