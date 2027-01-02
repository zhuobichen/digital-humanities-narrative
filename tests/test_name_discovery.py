# -*- coding: utf-8 -*-
"""没有 spaCy 也没有人物表时，从正文发现人名（《兄弟》实测 8/8，前 15 名里 14 个是真人物）。

这一层的存在理由：真机上没装 spaCy 中文模型、调用方又没给人物表时，
`characters` 会是空的 → 关系图为空，读者以为「这本书没有人物关系」。
它只给**候选**，结果里必须标注来源。
"""
from src.base.name_discovery import discover_characters
from src.base.ner import NamedEntityRecognizer
from src.base.document import parse_document
from src.pipeline import NarrativePipeline, RunConfig, run_document


SYNTH = """张三推开门，看见李四坐在桌边。
张三说：你怎么来了。李四说：我来看看你。
张三把钱放在桌上，李四没有拿。
王五从外面进来，张三和王五一起走了出去。
张三回头看了一眼李四，李四低着头。
王五说，走吧。张三说，等一等。
张三又坐回桌边，李四站了起来。"""


def test_discovers_names_without_dictionary():
    names = discover_characters(SYNTH, min_freq=2, top_k=10)
    assert {"张三", "李四", "王五"} <= set(names), names


def test_discovery_rejects_cross_word_and_common_words():
    text = ("他高兴地走了。时间过去了。宋钢知道的都说出来了。宋钢说，我没有。"
            "宋钢说，真的没有。宋钢说，你走吧。")
    names = discover_characters(text, min_freq=1, top_k=20)
    assert "宋钢" in names, names
    for junk in ("高兴", "时间", "宋钢知", "宋钢说"):
        assert junk not in names, f"{junk} 不该被当成人名：{names}"


def test_ner_falls_back_to_discovery_when_dictionary_is_empty():
    ner = NamedEntityRecognizer(backend="spacy", character_names=None, discover_min_freq=2)
    names = ner.extract_characters(SYNTH)
    assert {"张三", "李四"} <= set(names), names
    assert ner.discovered_names, "自动发现要记下来源，供上层写说明"


def test_auto_discover_can_be_turned_off():
    ner = NamedEntityRecognizer(backend="spacy", character_names=None,
                                auto_discover=False, discover_min_freq=2)
    assert ner.extract_characters(SYNTH) == []


def test_pipeline_notes_say_names_were_discovered():
    doc = parse_document(SYNTH)
    result = run_document(doc, RunConfig(pipeline=NarrativePipeline(), verbose=False))
    assert result.characters, "自动发现后不该是空人物集"
    note = " ".join(result.analysis_notes)
    assert "自动发现" in note and "候选" in note


def test_explicit_dictionary_is_not_marked_as_discovered():
    doc = parse_document(SYNTH)
    result = run_document(
        doc,
        RunConfig(pipeline=NarrativePipeline(character_names=["张三", "李四"]), verbose=False),
    )
    assert not any("自动发现" in n for n in result.analysis_notes)
