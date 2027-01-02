# -*- coding: utf-8 -*-
"""小句切分 / 身份揭晓句 / 结构化相对时间——三个新模块的行为约定。

它们都是为了抬高难例集分数而加的；这里把「为什么这么切」钉住，
避免以后调词表时把它们调坏。
"""
from datetime import datetime

import pytest

from src.base.clause import split_clauses
from src.base.identity_claims import find_identity_claims
from src.plot.timeline import TimelineExtractor, _relative_days


# ---- 小句切分 -------------------------------------------------------------
def test_comma_splits_into_clauses():
    clauses = split_clauses("张三骂了李四，又打了李四。")
    assert [c.text for c in clauses] == ["张三骂了李四，", "又打了李四。"]


def test_quote_frame_splits_and_marks_content_as_quoted():
    clauses = split_clauses("张三说李四偷了钱。")
    assert [c.text for c in clauses] == ["张三说", "李四偷了钱。"]
    assert clauses[0].quoted is False
    assert clauses[1].quoted is True, "「说」后面的内容是转述，不是事实"


def test_quote_verb_part_of_a_word_does_not_split():
    """答应 / 讲话 / 说话 里的「答」「讲」「说」不是引语框架。"""
    assert [c.text for c in split_clauses("林禾没有答应许舟的请求。")] == ["林禾没有答应许舟的请求。"]
    assert [c.text for c in split_clauses("他讲话很有条理。")] == ["他讲话很有条理。"]
    assert [c.text for c in split_clauses("他说的话没人在意。")] == ["他说的话没人在意。"]


def test_conditional_scope_extends_to_the_end_of_the_sentence():
    clauses = split_clauses("如果张三救了李四，李四就能活下来。")
    assert len(clauses) == 2
    assert all(c.conditional for c in clauses), "条件句的后半句也处在条件辖域内"


def test_clause_spans_are_offsets_into_the_sentence():
    text = "张三骂了李四，又打了李四。"
    for clause in split_clauses(text):
        start, end = clause.span
        assert text[start:end] == clause.text


# ---- 身份揭晓 -------------------------------------------------------------
@pytest.mark.parametrize("text,known,expected", [
    ("原来阿禾就是林禾。", {"阿禾", "林禾"}, ("阿禾", "林禾")),
    ("王德发笑了，原来老王就是王德发。", {"老王", "王德发"}, ("老王", "王德发")),
    ("阿妹哭了。原来阿妹就是李兰。", {"阿妹", "李兰"}, ("阿妹", "李兰")),
])
def test_reveal_sentence_yields_identity_claim(text, known, expected):
    claims = find_identity_claims(text, known)
    assert [(c.alias, c.canonical) for c in claims] == [expected]


def test_refusal_sentence_is_not_an_identity_claim():
    """「张三就是不去」是拒绝，不是「张三=不去」。"""
    assert find_identity_claims("张三就是不去。", {"张三", "李四"}) == []


def test_claim_requires_both_names_to_be_known():
    """两边都得是已知人物，否则「原来他就是那个人」会把路人当成角色。"""
    assert find_identity_claims("原来阿禾就是林禾。", {"阿禾"}) == []


# ---- 结构化相对时间 -------------------------------------------------------
@pytest.mark.parametrize("text,expected_days", [
    ("三天后，李四回到了村里。", 3),
    ("半个月前，王五见过赵六。", -15),
    ("第二天，张三救了李四。", 1),
    ("两个月以后，老刘回来了。", 60),
])
def test_relative_days_parses_amounts(text, expected_days):
    parsed = _relative_days(text)
    assert parsed is not None
    assert parsed[0] == expected_days


def test_relative_time_uses_the_anchor_when_given():
    extractor = TimelineExtractor(base_time=datetime(2000, 12, 31, 20, 0))
    events = extractor.extract_events(["三天后，张三救了李四。"], ["张三", "李四"])
    assert events and events[0].time is not None
    assert events[0].time.timestamp == datetime(2001, 1, 3, 20, 0)


def test_relative_time_stays_unresolved_without_anchor():
    """没锚点就不折算成具体日期——隔天重跑结果必须一致。"""
    extractor = TimelineExtractor()
    events = extractor.extract_events(["三天后，张三救了李四。"], ["张三", "李四"])
    assert events and events[0].time is not None
    assert events[0].time.timestamp is None
    assert "三天后" in events[0].raw_text
