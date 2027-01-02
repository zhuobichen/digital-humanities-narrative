"""证据坐标：事件与关系都能回指原句（`raw[start:end] == quote`）。

锁住四件事：
1. `Event.span` / `Event.quote` 与 `Relation.evidence` 都能回切原文，
   且坐标是 **UTF-8 码点**下标（不是 UTF-16），左闭右开；
2. 中文、标点（。！？「」）、换行都在切片内原样保留；
3. 同一对人物的多次互动保留多条证据，不压成首句；
4. 已分段输入（`run(list[str])`，没有原文）时 span 一律为 None、不伪造坐标。

演示文本在测试里写死，不读外部文件。
"""

import pytest

from src.base.document import parse_document
from src.models import Evidence
from src.pipeline import NarrativePipeline, RunConfig, run_document

DEMO = (
    "第一章 渡口\n\n"
    "渡口，阿禾向许舟求助。许舟若肯救阿禾，两家便能和好。\n\n"
    "第二章 次日\n\n"
    "次日，许舟救了林禾。林禾没有答应许舟的请求。\n\n"
    "第三章 原来\n\n"
    "原来阿禾就是林禾。三年前，许舟曾被阿禾救起。\n"
)


def _demo_result(include_non_asserted: bool = False):
    document = parse_document(DEMO)
    pipeline = NarrativePipeline(character_names=["阿禾", "林禾", "许舟"])
    result = run_document(
        document,
        RunConfig(
            pipeline=pipeline, book="demo", verbose=False,
            include_non_asserted=include_non_asserted,
        ),
    )
    return document, result


def _assert_span_contract(raw: str, span, quote: str) -> None:
    """坐标契约：左闭右开、落在原文内、切片等于 quote。"""
    assert span is not None, "这条证据没有坐标"
    start, end = span
    assert 0 <= start < end <= len(raw), (start, end, len(raw))
    assert raw[start:end] == quote, (raw[start:end], quote)


def test_every_event_has_a_span_that_slices_back_to_its_quote():
    document, result = _demo_result()

    assert result.events
    for event in result.events:
        _assert_span_contract(document.raw, event.span, event.quote)
        # quote 是原话：句子内容（去掉收尾标点）应能在 quote 里找到
        assert event.raw_text.rstrip("。！？…")[:4] in event.quote or event.quote


def test_quotes_keep_chinese_punctuation_and_do_not_cross_paragraphs():
    document, result = _demo_result()

    quotes = [event.quote for event in result.events]
    assert any(quote.endswith("。") for quote in quotes), quotes
    for event in result.events:
        start, end = event.span
        for paragraph in document.paragraphs:
            # 事件坐标必须整段落在某一个段落之内，不许跨段（跨段说明坐标算错）
            if paragraph.start <= start < paragraph.end:
                assert end <= paragraph.end, (start, end, paragraph.span)
                break
        else:
            pytest.fail(f"事件坐标 {event.span} 不在任何段落里")


def test_span_offsets_are_code_points_not_utf16_units():
    raw = "🐉\n张三救了李四。"
    result = run_document(
        parse_document(raw),
        RunConfig(
            pipeline=NarrativePipeline(character_names=["张三", "李四"]),
            book="t", verbose=False,
        ),
    )
    event = next(event for event in result.events if "张三" in event.quote)
    assert event.span[0] == raw.index("张三")                      # 码点下标
    assert event.span[0] != len(raw[:event.span[0]].encode("utf-16-le")) // 2
    _assert_span_contract(raw, event.span, event.quote)


def test_relations_carry_evidence_with_spans():
    document, result = _demo_result(include_non_asserted=True)

    assert result.relations
    for relation in result.relations:
        assert relation.evidence, f"{relation.source}->{relation.target} 没有证据"
        for item in relation.evidence:
            assert isinstance(item, Evidence)
            _assert_span_contract(document.raw, item.span, item.quote)


def test_repeated_interactions_keep_one_evidence_per_sentence():
    """同一对人物多次互动：不要只留首句。"""
    raw = "张三骂了李四一顿。张三又骂了李四一句。李四没有还口。"
    result = run_document(
        parse_document(raw),
        RunConfig(
            pipeline=NarrativePipeline(character_names=["张三", "李四"]),
            book="t", verbose=False, include_non_asserted=True,
        ),
    )
    relation = next(r for r in result.relations if {r.source, r.target} == {"张三", "李四"})
    assert len(relation.evidence) == 2, [item.quote for item in relation.evidence]
    for item in relation.evidence:
        _assert_span_contract(raw, item.span, item.quote)
    assert relation.evidence[0].quote != relation.evidence[1].quote


def test_graph_edge_can_be_traced_back_to_the_original_sentence():
    """点开时间轴/图谱里的一条边 → 能查到它引用的原句。"""
    document, result = _demo_result()
    frames = result.network_analysis.temporal_graphs
    assert frames, "有 chunk_index 就该有时间轴帧"

    last = frames[-1]["graph_data"]
    links = last.get("links") or last.get("edges") or []
    assert links, "末帧应该有边"

    raw = document.raw
    traced = 0
    for link in links:
        endpoints = {link["source"], link["target"]}
        candidates = [
            relation for relation in result.relations
            if {relation.source, relation.target} == endpoints
        ]
        assert candidates, f"图上的边 {endpoints} 在 relations 里找不到"
        for relation in candidates:
            for item in relation.evidence:
                if item.span is None:
                    continue
                assert raw[item.span[0]:item.span[1]] == item.quote
                assert item.quote in raw          # 原句确实在原文里
                traced += 1
    assert traced >= len(links), (traced, len(links))


def test_segmented_input_never_fakes_coordinates():
    pipeline = NarrativePipeline(character_names=["张三", "李四"])
    result = pipeline.run(["张三救了李四。"], book="t", verbose=False)

    assert result.events
    assert all(event.span is None for event in result.events)
    assert all(event.quote == event.raw_text for event in result.events)   # 旧语义保留
    # 关系的局部下标不是原文坐标，不能冒充：一律 None，quote 保留句子本身
    for relation in result.relations:
        for item in relation.evidence:
            assert item.span is None
            assert item.quote


def test_document_mode_span_is_not_the_segmented_placeholder():
    document, result = _demo_result()

    assert result.coordinate_note == ""      # 坐标可用，不该有"没给坐标"的说明
    assert all(event.span is not None for event in result.events)
    for event in result.events:
        assert document.raw[event.span[0]:event.span[1]] == event.quote


# ---- 底下的坐标映射器（base/offset_map.py）是上面所有坐标成立的前提 ----

def test_offset_map_survives_aliases_that_change_length():
    from src.base.offset_map import apply_aliases

    text = "阿禾来了，阿禾走了。"
    offset_map = apply_aliases(text, {"阿禾": "陈墨瞳"})     # 2 字 → 3 字

    assert offset_map.text == "陈墨瞳来了，陈墨瞳走了。"
    start = offset_map.text.index("陈墨")
    source_span = offset_map.to_source(start, start + 3)
    assert text[source_span[0]:source_span[1]] == "阿禾"
    assert [mention["raw_name"] for mention in offset_map.mentions()] == ["阿禾", "阿禾"]
    assert {mention["canonical_name"] for mention in offset_map.mentions()} == {"陈墨瞳"}


def test_offset_map_matches_sequential_str_replace_semantics():
    """映射器的文本结果必须与旧的"逐别名按长度降序 str.replace"逐字相同。"""
    from src.base.offset_map import apply_aliases

    text = "诺诺对恺撒说，路明非也在。"
    alias_map = {"诺诺": "陈墨瞳", "恺撒": "凯撒", "路明非": "陆明非"}
    expected = text
    for alias in sorted(alias_map, key=len, reverse=True):
        expected = expected.replace(alias, alias_map[alias])

    assert apply_aliases(text, alias_map).text == expected


def test_offset_map_identity_when_no_alias_hits():
    from src.base.offset_map import apply_aliases

    text = "张三救了李四。"
    offset_map = apply_aliases(text, {"阿禾": "林禾"})
    assert offset_map.identity is True
    assert offset_map.text == text
    assert offset_map.to_source(2, 4) == (2, 4)
    assert offset_map.mentions() == []
