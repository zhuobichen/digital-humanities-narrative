# -*- coding: utf-8 -*-
"""身份揭晓句：「原来阿禾就是林禾」——把两个称呼判成同一人。

为什么单独一层
--------------
别名合并（``base/alias.py``）靠的是**名字本身像不像**（同姓、包含关系、编辑距离），
但「阿禾」和「林禾」在字面上毫无关系，只有读到揭晓句才知道是同一人。难例集
「别名揭晓」类 17% 的通过率就是这么来的。

这里只认**明确的揭晓句式**，不猜：

- ``原来 A 就是 B`` / ``A 原来就是 B`` / ``A 就是 B``（前后都是已知人物时才认）
- ``A 本名（叫）B`` / ``A 原名（叫）B`` / ``A 真名（叫）B``
- ``A 又名（叫）B`` / ``A 绰号（叫）B``

三条保守原则：
1. 两个名字都必须在**已知人物集合**里，否则「原来他就是那个人」这类会误判；
2. ``就是`` 前面若不是「原来/其实/原来就」这类断言词，**不认**（"张三就是不去"是拒绝，
   不是身份）；
3. 结论是**可撤销的候选**：返回 ``IdentityClaim`` 列表，由调用方决定是否合并，
   并在结果里留痕。原文没被改写。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# 「原来 A 就是 B」：断言词 + 两个称呼
_REVEAL_PATTERNS = (
    re.compile(r"(?:原来|其实|敢情|方才明白)(?P<a>[^，。！？；\s]{2,6}?)(?:就)?是(?:那)?(?P<b>[^，。！？；\s]{2,6})"),
    re.compile(r"(?P<a>[^，。！？；\s]{2,6}?)(?:原来|其实)就是(?:那)?(?P<b>[^，。！？；\s]{2,6})"),
    re.compile(r"(?P<a>[^，。！？；\s]{2,6}?)(?:本名|原名|真名|又名|外号|绰号)(?:叫|是)?(?P<b>[^，。！？；\s]{2,6})"),
)

# 「A 就是 B」里 A 前面若是这些字，句子是"拒绝/否定"，不是身份断言
_REJECT_BEFORE = ("不", "别", "偏", "才", "硬")


@dataclass(frozen=True)
class IdentityClaim:
    """一条「这两个称呼是同一人」的候选结论。"""

    alias: str
    canonical: str
    evidence: str   # 触发它的原句片段
    pattern: str    # 哪条规则命中的，便于排查


def _clean(name: str, known: set[str]) -> str:
    """把捕获到的名字收敛到已知人物名（允许带前缀助词，如「那阿禾」）。"""
    name = name.strip(" 　，。！？；：、“”「」（）()")
    if name in known:
        return name
    for candidate in sorted(known, key=len, reverse=True):
        if name.endswith(candidate) or name.startswith(candidate):
            return candidate
    return ""


def find_identity_claims(text: str, known_names) -> list[IdentityClaim]:
    """从原文里找出「这两个称呼是同一人」的候选结论。

    Args:
        text: 原文（或分析副本；结论里的两个名字必须在 ``known_names`` 里）
        known_names: 已知人物名集合

    Returns:
        ``IdentityClaim`` 列表，按出现顺序；同一对只留一条。
    """
    known = {n for n in known_names if n}
    if not known or not text:
        return []

    claims: list[IdentityClaim] = []
    seen: set[tuple[str, str]] = set()
    for pattern in _REVEAL_PATTERNS:
        for match in pattern.finditer(text):
            raw_a = match.group("a")
            # 「不/别/偏/才」开头的 A 说明这是"就是不去"这类拒绝句
            before = text[max(0, match.start("a") - 1):match.start("a")]
            if before and before in _REJECT_BEFORE:
                continue
            a = _clean(raw_a, known)
            b = _clean(match.group("b"), known)
            if not a or not b or a == b:
                continue
            # 断言词必须在 A 之前或紧邻，避免「A 就是 B」这种泛化把任意两句连起来
            window = text[max(0, match.start() - 4):match.start()]
            if "原来" not in match.group(0) and "其实" not in match.group(0) \
                    and "本名" not in match.group(0) and "原名" not in match.group(0) \
                    and "真名" not in match.group(0) and "又名" not in match.group(0) \
                    and "外号" not in match.group(0) and "绰号" not in match.group(0):
                continue
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            claims.append(IdentityClaim(
                alias=a,
                canonical=b,
                evidence=match.group(0),
                pattern=pattern.pattern[:24],
            ))
    return claims
