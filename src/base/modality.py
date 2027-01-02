"""句子情态：这句说的是「已经发生」，还是条件 / 否定 / 转述 / 愿望。

为什么需要它
------------
事件抽取的触发词只看「句子里有没有动作词」，所以

    「许舟若肯救阿禾，两家便能和好。」

这种**假设句**也会被当成一条「已发生的救援」。下游的关系网络、因果链、
命运预测全部是「基于已发生」的计算，把假设句算进去等于凭空造事实。
这里给每一句（进而每一个事件、每一条关系）贴一个情态标签，下游默认只认
``asserted``。

判据是**词面规则**（不联网、不调模型），按固定优先级逐条匹配，第一个命中的
就是该句情态。词表刻意保守：**宁可漏判成 asserted，也不要把正常陈述误判成
否定**——误判会静默吞掉真事件，比漏判更糟。

优先级（先匹配先赢）
--------------------
1. ``conditional`` 条件：如果 / 要是 / 倘若 / 假如 / 假使 / 万一 / 如若 / 若 / 一旦
2. ``reported``    转述：听说 / 据说 / 据传 / 传闻言辞 一类，以及「说，」「说：」
   这种引语框架
3. ``wish``        愿望：但愿 / 希望 / 盼望 / 祈愿 / 希冀
4. ``negated``     否定：没有 / 不曾 / 未曾 / 未能 / 并未 / 尚未 / 从未 / 不再 / 未（除「未来」）
5. ``asserted``    其余全部算已发生（默认值）

已知局限（别把它当句法分析）
--------------------------
- 只按**句**判，不切分句内小句：「他没说许舟救了阿禾」整句算 negated，
  而实际上「救」只是被转述的内容。
- ``若`` 只排除了「若干」；``说`` 只在紧跟标点（，,：:）时才算引语框架，
  所以「他说他救了阿禾」仍是 asserted——这类要靠句法模型，当前这台机器上
  没有可用句法模型（见 ``network/directed_relations.py`` 的说明）。
- 只认标签，不做语义消解：条件句里已经发生的事实（「如果他昨天救过人，
  今天就不该在这」）也会被判成 conditional。保守方向仍然是「不当作已发生」。
"""

from __future__ import annotations

import re
from typing import Iterable

# 允许的取值。Event.modality / Relation.modality 只应取这几个之一。
ASSERTED = "asserted"
CONDITIONAL = "conditional"
NEGATED = "negated"
REPORTED = "reported"
WISH = "wish"

MODALITIES: tuple[str, ...] = (ASSERTED, CONDITIONAL, NEGATED, REPORTED, WISH)

# 「已发生」的集合：下游只认它（当前就是 {asserted}，留成集合方便以后加
# 「历史完成」这类细分时只改这里）
ASSERTED_SET = frozenset({ASSERTED})

# ---- 词表 ---------------------------------------------------------------
# 条件：若/如果/要是…；「若干」不是条件，排除掉
_CONDITIONAL_RE = re.compile(r"如果|要是|倘若|假如|假使|万一|如若|一旦|若(?!干)")

# 转述：传闻词 + 引语框架（「说，」「说：」这种）
_REPORTED_RE = re.compile(r"听说|据说|据传|据闻|传闻|传言|传说|转述|(?:说|称|讲)[，,：:]")

# 愿望：注意不收「愿」单字——「愿意」是能愿动词，不是愿望句
_WISH_RE = re.compile(r"但愿|希望|盼望|祈愿|希冀|巴不得")

# 否定：不收「不」单字（「不满」「不错」会被误杀），「未」排除「未来」
_NEGATED_RE = re.compile(r"没有|没在|不曾|未曾|未能|并未|尚未|从未|不再|并没|未(?!来)")

_ORDERED_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (CONDITIONAL, _CONDITIONAL_RE),
    (REPORTED, _REPORTED_RE),
    (WISH, _WISH_RE),
    (NEGATED, _NEGATED_RE),
)


def classify_modality(text: str) -> str:
    """判断一句（或一段）文本的情态标签。

    Args:
        text: 待判定的文本（通常是一句）

    Returns:
        ``asserted`` / ``conditional`` / ``negated`` / ``reported`` / ``wish``
        之一；空文本按 ``asserted`` 处理（没有否定证据就不否定）。
    """
    if not text:
        return ASSERTED
    for modality, pattern in _ORDERED_RULES:
        if pattern.search(text):
            return modality
    return ASSERTED


def is_asserted(text: str) -> bool:
    """这句是不是「已发生」的陈述。"""
    return classify_modality(text) in ASSERTED_SET


def filter_asserted(items: Iterable, attr: str = "modality") -> list:
    """按情态筛出「已发生」的条目（事件 / 关系都能用）。

    没有该属性的对象按 asserted 处理（兼容第三方注入的抽取器）。
    """
    return [item for item in items if getattr(item, attr, ASSERTED) in ASSERTED_SET]


def count_modalities(items: Iterable) -> dict[str, int]:
    """统计情态分布：``{asserted: n, conditional: m, ...}``，只列出现过的。"""
    counts: dict[str, int] = {}
    for item in items:
        modality = getattr(item, "modality", ASSERTED)
        counts[modality] = counts.get(modality, 0) + 1
    return counts
