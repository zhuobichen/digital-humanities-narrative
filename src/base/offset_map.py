"""把「改写后的文本」的下标映射回「原文」的下标。

为什么需要它
------------
流水线为了分析会把别名替换成规范名（「阿禾」→「林禾」），替换后文本长度都可能变。
但下游（报告/界面/证据）要求 span 指向**原文**：``raw[start:end] == quote``，
而且 quote 必须是原话（原称谓不能被改掉）。所以替换时不能只留下新文本，
得同时留下一张「新文本第 i 个字，来自原文哪一段」的表。

做法
----
``apply_aliases(text, alias_map)`` 复现 ``str.replace`` 的**逐别名、按长度降序、
单遍**语义（先长的先替，短别名不会再命中长别名产出的规范名内部），
同时维护每个字符的来源区间：

    输出字符 j 的原文来源 = [starts[j], ends[j])

一个别名被整体替换成 N 个规范名字符时，这 N 个字符都记成**同一个**来源区间
（整段别名）。所以把 [s, e) 映回原文时，起点取第 s 个字符的来源起点、终点取第
e-1 个字符的来源终点——恰好覆盖完整的原称谓，quote 切出来就是原话。

坐标契约与 ``src/base/document.py`` 一致：Unicode 码点下标、左闭右开。
只用标准库。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class TextOffsetMap:
    """改写后的文本 + 到原文的下标映射。

    ``identity=True`` 表示这次改写没有发生任何替换（文本与原文逐字相同），
    所有映射都是恒等映射，也就不必真的存两张下标表。
    """

    text: str
    source_length: int
    starts: Optional[tuple[int, ...]] = None
    ends: Optional[tuple[int, ...]] = None
    identity: bool = True
    # 被替换掉的区间：(源起点, 源终点, 原称谓, 规范名)
    replacements: tuple[tuple[int, int, str, str], ...] = ()

    def __len__(self) -> int:
        return len(self.text)

    def to_source(self, start: int, end: int) -> Optional[tuple[int, int]]:
        """把 ``self.text[start:end]`` 映射回 ``source[start:end]``。

        Returns:
            (源起点, 源终点)；越界或空区间返回 None（宁可没有坐标，也不给错坐标）。
        """
        if start < 0 or end < start or end > len(self.text):
            return None
        if self.identity:
            return (start, end)
        if start == end:
            anchor = self.starts[start] if start < len(self.starts) else self.source_length
            return (anchor, anchor)
        return (self.starts[start], self.ends[end - 1])

    def original_slice(self, source: str, start: int, end: int) -> Optional[str]:
        """映射后直接从原文切一刀，返回原话（回切失败返回 None）。"""
        mapped = self.to_source(start, end)
        if mapped is None:
            return None
        return source[mapped[0]:mapped[1]]

    def mentions(self) -> list[dict]:
        """被替换的提及：``[{span, raw_name, canonical_name}, ...]``（源坐标）。"""
        return [
            {"span": (s, e), "raw_name": raw_name, "canonical_name": canonical}
            for s, e, raw_name, canonical in self.replacements
        ]


def identity_map(text: str) -> TextOffsetMap:
    """不做替换时的恒等映射。"""
    return TextOffsetMap(text=text, source_length=len(text))


def apply_aliases(text: str, alias_map: dict[str, str]) -> TextOffsetMap:
    """按别名表替换 ``text``，同时记下每个字符的来源区间。

    替换语义与旧的 ``for alias in sorted_aliases: text = text.replace(alias, canon)``
    **完全一致**（逐别名、长别名先、单遍），差别只在于现在多产出一张下标表：

    Args:
        text: 原文（这一段）
        alias_map: {别名: 规范名}

    Returns:
        ``TextOffsetMap``；``.text`` 是分析用的规范名文本，
        用 ``.to_source(s, e)`` 把它上面的坐标换回原文坐标。
    """
    aliases = sorted((alias for alias in alias_map if alias), key=len, reverse=True)
    if not aliases or not text:
        return identity_map(text)

    current = text
    starts = list(range(len(text)))
    ends = list(range(1, len(text) + 1))
    replacements: list[tuple[int, int, str, str]] = []
    changed = False

    for alias in aliases:
        # str.find 是 C 速度：这段里没有这个别名就整轮跳过（长文里的常态）
        if alias not in current:
            continue
        canonical = alias_map[alias]
        m = len(alias)
        out_chars: list[str] = []
        out_starts: list[int] = []
        out_ends: list[int] = []
        i = 0
        n = len(current)
        while i < n:
            if current.startswith(alias, i):
                source_start = starts[i]
                source_end = ends[i + m - 1]
                # 整段别名换成的每个规范名字符都记同一个来源区间：
                # 这样按字符切时起点/终点都落在原称谓的边界上
                for char in canonical:
                    out_chars.append(char)
                    out_starts.append(source_start)
                    out_ends.append(source_end)
                i += m
            else:
                out_chars.append(current[i])
                out_starts.append(starts[i])
                out_ends.append(ends[i])
                i += 1
        new_text = "".join(out_chars)
        if new_text == current:
            continue
        replacements.extend(_scan_replacements(current, alias, canonical, starts, ends))
        current = new_text
        starts, ends = out_starts, out_ends
        changed = True

    if not changed:
        return identity_map(text)
    return TextOffsetMap(
        text=current,
        source_length=len(text),
        starts=tuple(starts),
        ends=tuple(ends),
        identity=False,
        replacements=tuple(replacements),
    )


def _scan_replacements(
    text: str,
    alias: str,
    canonical: str,
    starts: list[int],
    ends: list[int],
) -> list[tuple[int, int, str, str]]:
    """单独扫一遍，把这一步被替换的每个位置记成源坐标区间。"""
    found: list[tuple[int, int, str, str]] = []
    m = len(alias)
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(alias, i):
            found.append((starts[i], ends[i + m - 1], alias, canonical))
            i += m
        else:
            i += 1
    return found
