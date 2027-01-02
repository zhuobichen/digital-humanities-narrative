"""别名归一不再改写正文：quote / 证据一律取自原文，规范名单独放 mentions。

背景：旧实现按别名表把正文依次替换（阿禾 → 林禾），后续所有步骤看到的都是改过的
文本——事件里写着「许舟救了林禾」，可原文是「阿禾」。这与「原文只读、提及位置关联
人物 ID」相反。现在：

1. **底线**（必须做，这里有测试）：所有 `quote` / `span` / 证据都从原文切，
   原文里的「阿禾」不会被换成「林禾」；
2. 事件与证据同时能拿到 `raw_name`（原称谓）与 `canonical_name`（规范名）。

演示文本在测试里写死，不读外部文件。
"""

from src.base.document import parse_document
from src.pipeline import NarrativePipeline, RunConfig, run_document

DEMO = (
    "第一章 渡口\n\n"
    "渡口，阿禾向许舟求助。许舟若肯救阿禾，两家便能和好。\n\n"
    "第二章 次日\n\n"
    "次日，许舟救了林禾。林禾没有答应许舟的请求。\n\n"
    "第三章 原来\n\n"
    "原来阿禾就是林禾。三年前，许舟曾被阿禾救起。\n"
)


def _demo_result(include_non_asserted: bool = True):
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


def test_quotes_keep_the_original_mention_instead_of_the_canonical_name():
    """底线条：原文写「阿禾」，quote 就是「阿禾」，不是被替换后的「林禾」。"""
    document, result = _demo_result()
    raw = document.raw

    rescue = next(e for e in result.events if "曾被" in e.raw_text)
    assert "阿禾" in rescue.quote
    assert "林禾" not in rescue.quote          # 归一结果不许漏进原文切片
    assert raw[rescue.span[0]:rescue.span[1]] == rescue.quote
    assert rescue.raw_text == rescue.quote     # 事件文本也回到原话


def test_no_quote_or_evidence_comes_from_the_rewritten_text():
    """所有事件与关系证据：切片必须等于原文，且不许出现被改写痕迹。"""
    document, result = _demo_result()
    raw = document.raw

    for event in result.events:
        assert event.span is not None
        assert raw[event.span[0]:event.span[1]] == event.quote
        for mention in event.mentions:
            # 每个提及的原称谓必须原样出现在原文切片里
            assert mention.raw_name in event.quote
            assert raw[mention.span[0]:mention.span[1]] == mention.quote == mention.raw_name

    for relation in list(result.relations) + list(result.relations_excluded):
        for item in relation.evidence:
            assert item.span is not None
            assert raw[item.span[0]:item.span[1]] == item.quote
            for mention in item.mentions:
                assert raw[mention.span[0]:mention.span[1]] == mention.raw_name


def test_event_mentions_carry_both_raw_name_and_canonical_name():
    """事件里同时拿到 raw_name（阿禾）与规范名（林禾），且坐标指回原称谓。"""
    document, result = _demo_result()
    raw = document.raw

    rescue = next(e for e in result.events if "曾被" in e.raw_text)
    alias_mentions = [m for m in rescue.mentions if m.raw_name != m.canonical_name]
    assert alias_mentions, rescue.mentions

    mention = alias_mentions[0]
    assert mention.raw_name == "阿禾"
    assert mention.canonical_name == "林禾"
    assert raw[mention.span[0]:mention.span[1]] == "阿禾"
    # 规范名仍然出现在事件的 participants 里（分析侧不受影响）
    assert "林禾" in rescue.characters


def test_plain_mentions_are_recorded_as_self_mapping():
    """本来就叫规范名的提及：raw_name == canonical_name，也带坐标。"""
    document, result = _demo_result()

    rescue = next(e for e in result.events if "曾被" in e.raw_text)
    plain = [m for m in rescue.mentions if m.raw_name == m.canonical_name]
    assert [m.raw_name for m in plain] == ["许舟"]


def test_relation_evidence_mentions_are_mapped_too():
    document, result = _demo_result(include_non_asserted=True)

    evidence = [
        item for relation in result.relations for item in relation.evidence
        if "阿禾" in item.quote
    ]
    assert evidence, "演示文本里应该有带「阿禾」的证据句"
    for item in evidence:
        pairs = {(m.raw_name, m.canonical_name) for m in item.mentions}
        assert ("阿禾", "林禾") in pairs


def test_analysis_still_uses_canonical_names():
    """正文不改写 ≠ 分析不归一：人物表仍是规范名。"""
    _document, result = _demo_result()

    assert "林禾" in result.characters
    assert "阿禾" not in result.characters
    assert any(
        group["canonical_name"] == "林禾" and "阿禾" in group["aliases"]
        for group in result.alias_groups
    )


def test_segmented_input_has_no_mentions_because_there_are_no_coordinates():
    pipeline = NarrativePipeline(character_names=["张三", "李四"])
    result = pipeline.run(["张三救了李四。"], book="t", verbose=False)

    for event in result.events:
        assert event.span is None
        assert event.mentions == []
    for relation in result.relations:
        for item in relation.evidence:
            assert item.span is None
            assert item.mentions == []
