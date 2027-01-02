"""事件抽取语义：0~n 个事件由"有没有动作"决定，不由"有没有输入"决定。

锁住 B2 的三条要求：
1. 无触发词的描写段 → 0 个事件；含动作（如"救了"）→ ≥1 个事件；
2. 一段可以产多个事件（逐句判定），也可以一个都不产；
3. 相对时间不再拿墙上时钟当故事内基准：没有锚点就保留表达，
   文内有绝对时间锚点就用锚点，隔天重跑结果完全一致。
"""

from datetime import datetime

from src.base.document import parse_document
from src.plot.timeline import TimelineExtractor
from src.pipeline import NarrativePipeline, RunConfig, run_document

CHARACTERS = ["张三", "李四", "王五"]

# 纯静态描写：没有任何动作/互动/状态变化触发词
QUIET = "山水之间，一片寂静。远处只有风声。"


def test_paragraph_without_action_trigger_yields_no_event():
    extractor = TimelineExtractor()
    assert extractor.extract_events([QUIET], CHARACTERS) == []
    # 连参与者都不传也一样：没有动作就不是事件
    assert extractor.extract_events([QUIET]) == []


def test_time_word_alone_does_not_create_an_event():
    """有时间没有动作：时间词只提供时间，不该凭空产事件。"""
    extractor = TimelineExtractor()
    assert extractor.extract_events(["2024年1月15日。夜色安静。"], CHARACTERS) == []


def test_rescue_trigger_yields_at_least_one_event():
    extractor = TimelineExtractor()
    events = extractor.extract_events(["张三救了李四。"], CHARACTERS)
    assert len(events) >= 1
    assert events[0].characters == ["张三", "李四"]
    assert "救" in events[0].raw_text


def test_one_paragraph_can_yield_multiple_events_or_none():
    extractor = TimelineExtractor()
    mixed = "张三走进屋里。张三喊了一声。屋子空了。"
    events = extractor.extract_events([mixed], CHARACTERS)
    assert len(events) == 2, [e.raw_text for e in events]   # 第三句没有触发词，不产事件
    assert all("屋子空了" not in e.raw_text for e in events)


def test_relative_time_without_anchor_keeps_expression_instead_of_using_wall_clock():
    extractor = TimelineExtractor()
    events = extractor.extract_events(["昨天，张三救了李四。"], CHARACTERS)
    assert events
    time_info = events[0].time
    assert time_info is not None
    assert time_info.type == "relative"
    assert time_info.reference == "昨天"
    assert time_info.timestamp is None          # 没有基准就不折算
    assert "昨天" in events[0].raw_text          # 原文片段保留


def test_absolute_anchor_in_text_resolves_following_relative_time():
    texts = ["2024年1月15日，张三救了李四。", "昨天，王五来了。"]
    events = TimelineExtractor().extract_events(texts, CHARACTERS)

    wang = next(e for e in events if "王五" in e.characters)
    assert wang.time is not None
    assert wang.time.timestamp == datetime(2024, 1, 14)   # 锚点 - 1 天，不是"今天"


def test_explicit_base_time_still_resolves_relative_time():
    extractor = TimelineExtractor(base_time=datetime(2024, 3, 1))
    events = extractor.extract_events(["昨天，张三救了李四。"], CHARACTERS)
    assert events[0].time.timestamp == datetime(2024, 2, 29)   # 闰年 2 月


def test_default_constructor_has_no_wall_clock_base():
    """直接锁住 `base_time or datetime.now()` 这个写法不许回来。"""
    assert TimelineExtractor().base_time is None


def test_two_runs_on_different_days_are_identical(monkeypatch):
    """隔天重跑必须一致：把 time 模块里的 datetime.now() 换成两个不同日期再比。"""
    from src.plot import timeline as timeline_module

    class FakeDatetime(datetime):
        fixed_now = datetime(2001, 1, 1)

        @classmethod
        def now(cls, tz=None):
            return cls.fixed_now

    monkeypatch.setattr(timeline_module, "datetime", FakeDatetime)
    texts = ["昨天，张三救了李四。", "2024年1月15日，王五来了。", QUIET]

    FakeDatetime.fixed_now = datetime(2001, 1, 1)
    first = [e.model_dump() for e in TimelineExtractor().extract_events(texts, CHARACTERS)]

    FakeDatetime.fixed_now = datetime(2031, 7, 7)
    second = [e.model_dump() for e in TimelineExtractor().extract_events(texts, CHARACTERS)]

    assert first == second


def test_headingless_document_is_not_collapsed_into_one_event():
    """匿名章（title=""）不等于"整章一个事件"：事件仍然逐句判定。"""
    document = parse_document("张三推门进来。\n山水之间，一片寂静。\n张文远。")
    assert document.num_chapters == 1
    assert document.chapters[0].title == ""

    events = TimelineExtractor().extract_events(document.paragraph_texts(), CHARACTERS)
    assert len(events) == 1
    assert "推门" in events[0].raw_text


def test_pipeline_survives_a_document_with_zero_events():
    """0 事件的文档也要能跑完整条流水线（因果/命运/生成不许崩）。"""
    document = parse_document(QUIET + "\n烛火安静。")
    pipeline = NarrativePipeline(strict_dict_mode=True, character_names=CHARACTERS)
    result = run_document(document, RunConfig(pipeline=pipeline, book="test", verbose=False))

    assert result.events == []
    assert result.causal_chains == []
    assert result.story
