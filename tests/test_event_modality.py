"""情态门：条件 / 否定 / 转述 / 愿望不算「已发生」。

锁住三件事：
1. 事件带 ``modality``，至少区分 asserted / conditional / negated / reported / wish；
2. 下游（关系网络、因果链、叙事弧、命运预测）**默认只认 asserted**，
   非 asserted 的不删除：事件留在 ``events`` 里、关系进 ``relations_excluded``；
3. 三章演示文本（就是原报告验收用的那一份）跑完，asserted 的救援事件恰好 2 条，
   条件句那条是 conditional 且不进已发生集合。

演示文本在这里写死，不读任何外部文件——这样测试是自洽的，目录换了也不失败。
"""

import pytest

from src.base.document import parse_document
from src.base.modality import (
    ASSERTED,
    CONDITIONAL,
    MODALITIES,
    NEGATED,
    REPORTED,
    WISH,
    classify_modality,
)
from src.pipeline import NarrativePipeline, RunConfig, run_document

# 三章演示：第一章是条件句（没发生），第二章一次已发生的救援 + 一次否定，
# 第三章揭穿别名并交代三年前那次已发生的救援。
DEMO = (
    "第一章 渡口\n\n"
    "渡口，阿禾向许舟求助。许舟若肯救阿禾，两家便能和好。\n\n"
    "第二章 次日\n\n"
    "次日，许舟救了林禾。林禾没有答应许舟的请求。\n\n"
    "第三章 原来\n\n"
    "原来阿禾就是林禾。三年前，许舟曾被阿禾救起。\n"
)

DEMO_NAMES = ["阿禾", "林禾", "许舟"]


def _run_demo(include_non_asserted: bool = False):
    document = parse_document(DEMO)
    pipeline = NarrativePipeline(character_names=DEMO_NAMES)
    return run_document(
        document,
        RunConfig(
            pipeline=pipeline,
            book="demo",
            verbose=False,
            include_non_asserted=include_non_asserted,
        ),
    )


def test_modality_labels_cover_the_five_cases():
    assert set(MODALITIES) == {ASSERTED, CONDITIONAL, NEGATED, REPORTED, WISH}
    assert classify_modality("许舟救了林禾。") == ASSERTED
    assert classify_modality("许舟若肯救阿禾，两家便能和好。") == CONDITIONAL
    assert classify_modality("林禾没有答应许舟的请求。") == NEGATED
    assert classify_modality("据说许舟救了林禾。") == REPORTED
    assert classify_modality("但愿许舟能救阿禾。") == WISH
    # 「曾」是过去时标记，不是否定——三年前那次救援必须仍算已发生
    assert classify_modality("三年前，许舟曾被阿禾救起。") == ASSERTED


def test_demo_has_exactly_two_asserted_rescues():
    """原报告的验收：条件句不算已发生，已发生的救援恰好两条。"""
    result = _run_demo()

    rescues = [
        event for event in result.events
        if event.modality == ASSERTED and "救" in event.raw_text
    ]
    assert len(rescues) == 2, [e.raw_text for e in rescues]
    texts = [event.raw_text for event in rescues]
    assert any("许舟救了" in text for text in texts)          # 「许舟救了林禾」
    assert any("曾被" in text and "救起" in text for text in texts)  # 「…许舟曾被…救起」


def test_demo_first_chapter_help_request_is_asserted():
    """原报告第一章的验收：可确认一次求助。

    「渡口，阿禾向许舟求助。」是已发生的互动，必须进 asserted 集合；它和
    「救援」是两件事——救援仍只有两条（见上一条用例），不能把求助并进救援。
    """
    result = _run_demo()

    helps = [e for e in result.events if "求助" in (e.quote or e.raw_text or "")]
    assert len(helps) == 1
    assert helps[0].modality == ASSERTED
    # 与救援分开：救援事件里不得出现「求助」
    rescues = [e for e in result.events if "救" in e.raw_text and "求助" not in e.raw_text]
    assert all("求助" not in (e.raw_text or "") for e in rescues)


def test_conditional_sentence_is_labelled_and_kept_out_of_the_asserted_set():
    result = _run_demo()

    conditional = [e for e in result.events if "若肯救" in e.raw_text]
    assert len(conditional) == 1
    assert conditional[0].modality == CONDITIONAL
    # 事件没有被删掉（可查），但不在已发生集合里
    assert conditional[0] in result.events
    # 演示里 asserted 是 3 条：第一章的「求助」+ 第二章的「救了」+ 第三章的「救起」。
    # 原报告的第一章要求「可确认一次求助」，所以求助必须是 asserted，不能被漏掉。
    assert result.asserted_event_count == 3
    assert conditional[0] not in [
        e for e in result.events if e.modality == ASSERTED
    ]
    # 抽取单位下到小句后，条件句的两半各算一条（「若肯救」+「便能和好」）：
    # 后半句也在条件辖域内，所以 conditional 是 2，而不是 1。
    assert result.modality_counts == {CONDITIONAL: 2, ASSERTED: 3, NEGATED: 1}


def test_negated_minimal_case():
    event = _run_texts(["张三没有救李四。"])[0]
    assert event.modality == NEGATED


def test_reported_minimal_case():
    event = _run_texts(["据说张三救了李四。"])[0]
    assert event.modality == REPORTED


def test_wish_minimal_case():
    event = _run_texts(["但愿张三能救李四。"])[0]
    assert event.modality == WISH


def _run_texts(texts):
    from src.plot.timeline import TimelineExtractor

    return TimelineExtractor().extract_events(texts, ["张三", "李四"])


def test_downstream_uses_asserted_events_by_default():
    """因果链 / 叙事弧 / 命运预测默认只吃 asserted。"""
    result = _run_demo()

    assert len(result.causal_chains) == result.asserted_event_count == 3
    assert all(chain.event.modality == ASSERTED for chain in result.causal_chains)
    arc_total = sum(len(stage) for stage in result.narrative_arc.model_dump().values())
    assert arc_total == 3
    assert {"若肯救"} & {
        stage_event["raw_text"] for stage in result.narrative_arc.model_dump().values()
        for stage_event in stage
    } == set()


def test_network_and_timeline_default_to_asserted_relations_only():
    result = _run_demo()

    assert result.relations, "演示文本里 asserted 的关系不该被全部挡掉"
    assert all(rel.modality == ASSERTED for rel in result.relations)
    # 被挡下的关系不悄悄丢：留在 relations_excluded 里，情态也标着
    assert result.relations_excluded
    assert {rel.modality for rel in result.relations_excluded} == {CONDITIONAL, NEGATED}
    assert result.relation_modality_counts == {ASSERTED: 3, CONDITIONAL: 1, NEGATED: 1}

    # 时间轴图谱只由 asserted 关系构成
    frames = result.network_analysis.temporal_graphs or []
    assert frames
    edge_pairs = {
        frozenset((link["source"], link["target"]))
        for link in (frames[-1]["graph_data"].get("links") or frames[-1]["graph_data"].get("edges") or [])
    }
    assert edge_pairs == {frozenset((rel.source, rel.target)) for rel in result.relations}


def test_switch_restores_the_old_include_everything_behaviour():
    """显式开关：打开后非 asserted 也参与计算（旧行为），但标签仍然标着。"""
    result = _run_demo(include_non_asserted=True)

    assert result.include_non_asserted is True
    assert result.relations_excluded == []
    assert len(result.causal_chains) == len(result.events) == 6
    assert result.asserted_event_count == 3          # 标注不受开关影响
    assert {rel.modality for rel in result.relations} == {ASSERTED, CONDITIONAL, NEGATED}


def test_quick_analysis_reports_asserted_and_total_separately():
    pipeline = NarrativePipeline(character_names=DEMO_NAMES)
    quick = pipeline.quick_analysis(parse_document(DEMO).paragraph_texts())

    assert quick["num_events"] == 3                   # 已发生（求助 / 救了 / 救起）
    assert quick["num_events_all"] == 6               # 含条件（两半）/否定
    assert quick["modality_counts"] == {CONDITIONAL: 2, ASSERTED: 3, NEGATED: 1}


@pytest.mark.parametrize("sentence,expected", [
    ("张三救了李四。", ASSERTED),
    ("如果张三救了李四，李四就会活下来。", CONDITIONAL),
    ("张三不曾救过李四。", NEGATED),
    ("听说张三救了李四。", REPORTED),
    ("希望张三能救李四。", WISH),
    # 保守方向：不该被误判成否定的正常陈述
    ("张三对安排有些不满。", ASSERTED),
    ("张三谈到了未来。", ASSERTED),          # 「未来」不是否定
    ("张三救下了李四。", ASSERTED),
])
def test_classifier_keeps_plain_statements_asserted(sentence, expected):
    assert classify_modality(sentence) == expected
