"""文档解析：把原文切成 章 → 段 → 句，并保留能回切原文的坐标。

坐标契约（硬约束）
- 所有下标都是 **Unicode 码点**下标（Python ``str`` 的天然下标），左闭右开；
  对任意节点都有 ``raw[node.start:node.end] == node.text``。
- 不混入 UTF-16 下标：emoji / 扩展区汉字在 UTF-16 里占 2 个单元，在这里只占 1 个。

切分策略
- 段：一个非空行就是一段。这与既有入口的 ``text.splitlines()`` 行为一致，
  短行不会被并成一大段（否则「刘备。」这种短段会被别的段落吃掉）。
- 章：``第X章``/``第X回``/``楔子``·``序章``·``尾声``等标题行、Markdown ``#`` 标题行。
  整篇没有任何标题时归入一个匿名章（``title=""``）；匿名不代表整篇是一个事件，
  事件抽取仍然逐段进行（见 ``src.plot.timeline``）。
- 句：中文句末标点（。！？…；等）与紧跟的收尾引号；切不动的区段整段原样返回，
  不抛异常、不丢内容。

只用标准库，不引入第三方依赖。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# str.splitlines() 会按这些字符断行，行尾残留的也算分隔符（不算正文）
_LINE_BREAKS = "\r\n\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
# 中文（含常见半角）句末标点
_SENTENCE_END = "。！？!?…；;"
# 句末标点后面可能紧跟的收尾引号/括号，归入同一句
_SENTENCE_CLOSERS = "”’」』）)】》〉〕｝\"'"

# 标题行：第X章/回/节/卷…、楔子一类、Markdown 标题、Chapter N
_HEADING_PATTERNS = (
    re.compile(r"^第[0-9零〇一二三四五六七八九十百千万两]{1,10}[章回节卷篇幕场集部](?:[ 　].*)?$"),
    re.compile(r"^(?:序章|序言|前言|楔子|引子|后记|尾声|终章|番外)(?:[ 　].*)?$"),
    re.compile(r"^#{1,6}[ 　]*\S.*$"),
    re.compile(r"^Chapter[ 　]*\d+.*$", re.IGNORECASE),
)


def _is_space(ch: str) -> bool:
    return ch.isspace()


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """把 [start, end) 两端的空白剥掉，返回新的下标（仍是原文下标）。"""
    while start < end and _is_space(text[start]):
        start += 1
    while end > start and _is_space(text[end - 1]):
        end -= 1
    return start, end


@dataclass(frozen=True)
class Sentence:
    """句：``raw[start:end] == text``。"""

    start: int
    end: int
    text: str

    @property
    def span(self) -> tuple[int, int]:
        return (self.start, self.end)


@dataclass(frozen=True)
class Paragraph:
    """段：``raw[start:end] == text``，内部句子的坐标是整篇原文的绝对下标。"""

    start: int
    end: int
    text: str
    sentences: tuple[Sentence, ...] = ()

    @property
    def span(self) -> tuple[int, int]:
        return (self.start, self.end)

    def __len__(self) -> int:
        return len(self.sentences)


@dataclass(frozen=True)
class Chapter:
    """章：``raw[start:end]`` 覆盖标题行与正文。

    ``title`` 是标题行原文（Markdown 标题保留 ``#``，这样 ``raw[title_span]`` 也等于
    ``title``）；匿名章的 ``title == ""`` 且 ``title_span is None``。
    """

    title: str
    start: int
    end: int
    paragraphs: tuple[Paragraph, ...] = ()
    title_span: Optional[tuple[int, int]] = None

    @property
    def span(self) -> tuple[int, int]:
        return (self.start, self.end)


@dataclass(frozen=True)
class DocumentOptions:
    """解析选项。默认值就是流水线要的行为；关掉标题识别就整篇一个匿名章。"""

    detect_headings: bool = True


@dataclass(frozen=True)
class Document:
    """一份带坐标的文档。

    ``input_mode`` 只可能是 ``"document"``：本模块只对**原文**建坐标。
    已分段输入（旧的 ``run(texts)`` 路径）没有原文可回切，不走这里，
    结果里会标成 ``"segmented"`` 且不给坐标（见 ``src.pipeline.run``）。
    """

    raw: str
    chapters: tuple[Chapter, ...] = ()
    input_mode: str = "document"
    truncated_at: Optional[int] = None

    @property
    def paragraphs(self) -> tuple[Paragraph, ...]:
        return tuple(p for chapter in self.chapters for p in chapter.paragraphs)

    @property
    def sentences(self) -> tuple[Sentence, ...]:
        return tuple(s for p in self.paragraphs for s in p.sentences)

    @property
    def num_chapters(self) -> int:
        return len(self.chapters)

    def paragraph_texts(self) -> list[str]:
        """按原文顺序给出段落文本（喂给流水线的就是它）。"""
        return [p.text for p in self.paragraphs]

    def sentence_texts(self) -> list[str]:
        return [s.text for s in self.sentences]


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """按句末标点切句，返回 ``text`` 内的 (start, end) 列表。

    任何非空白字符都一定落在某个 span 里；切不动（没有标点）时整段一个 span。
    """
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if ch in _SENTENCE_END or ch in _LINE_BREAKS:
            end = index + 1
            # 「……」「？！」「。」这类连续标点，以及紧跟的引号/括号，都算同一句的收尾
            while end < length and (text[end] in _SENTENCE_END or text[end] in _SENTENCE_CLOSERS):
                end += 1
            spans.append((start, end))
            start = index = end
        else:
            index += 1
    if start < length:
        spans.append((start, length))

    trimmed: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        span_start, span_end = _trim(text, span_start, span_end)
        if span_end > span_start:
            trimmed.append((span_start, span_end))
    return trimmed


def split_sentences(text: str) -> list[str]:
    """按中文句末标点切句。切不动的区段整段返回，不抛异常。"""
    return [text[start:end] for start, end in split_sentence_spans(text)]


def _line_spans(raw: str) -> list[tuple[int, int]]:
    """逐行给出 (start, end)，end 不含行尾换行符。"""
    spans: list[tuple[int, int]] = []
    position = 0
    for line in raw.splitlines(keepends=True):
        content = line.rstrip(_LINE_BREAKS)
        spans.append((position, position + len(content)))
        position += len(line)
    return spans


def _heading_title(line: str) -> Optional[str]:
    for pattern in _HEADING_PATTERNS:
        if pattern.match(line):
            return line
    return None


def parse_document(raw: str, options: Optional[DocumentOptions] = None) -> Document:
    """把 UTF-8 原文解析成章/段/句三层结构，每层都带可回切的坐标。

    Args:
        raw: 原文（已解码的 Python str）
        options: 解析选项，默认识别标题行

    Returns:
        Document；空文本返回零章的 Document（不抛异常）。
    """
    options = options or DocumentOptions()

    chapters: list[Chapter] = []
    title = ""
    title_span: Optional[tuple[int, int]] = None
    chapter_start: Optional[int] = None
    chapter_end = 0
    paragraphs: list[Paragraph] = []

    def flush_chapter() -> None:
        """收束当前章（标题或正文至少有一段才收）。"""
        nonlocal title, title_span, chapter_start, chapter_end, paragraphs
        if chapter_start is None:
            return
        chapters.append(Chapter(
            title=title,
            start=chapter_start,
            end=chapter_end,
            paragraphs=tuple(paragraphs),
            title_span=title_span,
        ))
        title = ""
        title_span = None
        chapter_start = None
        chapter_end = 0
        paragraphs = []

    for line_start, line_end in _line_spans(raw):
        start, end = _trim(raw, line_start, line_end)
        if end <= start:  # 空行：不单独成段
            continue
        line = raw[start:end]

        heading = _heading_title(line) if options.detect_headings else None
        if heading is not None:
            flush_chapter()
            # 标题行同时开一个新章：章坐标从标题行开始
            chapter_start = start
            chapter_end = end
            title = heading
            title_span = (start, end)
            continue

        sentence_spans = split_sentence_spans(line)
        sentences = tuple(
            Sentence(start=start + s, end=start + e, text=line[s:e])
            for s, e in sentence_spans
        )
        paragraphs.append(Paragraph(start=start, end=end, text=line, sentences=sentences))
        if chapter_start is None:
            chapter_start = start
        chapter_end = end

    flush_chapter()
    return Document(raw=raw, chapters=tuple(chapters))
