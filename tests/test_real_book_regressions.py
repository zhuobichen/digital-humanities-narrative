# -*- coding: utf-8 -*-
"""真实长篇暴露的两个问题：证据重复计数、空关系图没有解释。

起因：用《兄弟》（42.6 万字，本地样本，不进仓库）跑一遍，发现
1. 同一条边的 evidence 里能出现 4 条完全相同的 span（最长那条边 5 条证据里 4 条重复），
   「证据条数」这个指标直接失真；
2. 机器没装 spaCy 中文模型、调用方又没给人物表时，人物为空 → 关系图为空，
   结果对象看不出原因，读者会以为「这本书没有人物关系」。
"""
import zipfile
from pathlib import Path

import pytest

from src.models import Evidence, Relation
from src.network.relations import RelationshipExtractor
from src.pipeline import NarrativePipeline, RunConfig, run_document
from src.base.document import parse_document


def _relation(source="甲", target="乙", evidences=None):
    return Relation(
        source=source,
        target=target,
        type="association",
        context_snippet="",
        context="",
        position=0,
        evidence=evidences or [],
    )


def test_duplicate_evidence_spans_are_collapsed(monkeypatch):
    """同一条边里同一个 span 只留一条；不同位置的证据必须保留。"""
    extractor = RelationshipExtractor()
    dup = Evidence(span=(0, 10), quote="同一句原文。")
    other = Evidence(span=(20, 30), quote="另一句原文。")
    rel = _relation(evidences=[dup, Evidence(span=(0, 10), quote="同一句原文。"), other])
    monkeypatch.setattr(extractor, "extract_relations", lambda text, chars: [rel])

    out = extractor.extract_relations_with_sentiment("任意文本", ["甲", "乙"])

    assert len(out) == 1
    assert [e.span for e in out[0].evidence] == [(0, 10), (20, 30)], "重复 span 要折叠，不同位置要保留"


def test_identical_relation_records_are_collapsed(monkeypatch):
    """(source,target,type,证据位置) 完全相同的两条记录只留一条。"""
    extractor = RelationshipExtractor()
    ev = Evidence(span=(0, 10), quote="同一句原文。")
    a = _relation(evidences=[ev])
    b = _relation(evidences=[Evidence(span=(0, 10), quote="同一句原文。")])
    monkeypatch.setattr(extractor, "extract_relations", lambda text, chars: [a, b])

    out = extractor.extract_relations_with_sentiment("任意文本", ["甲", "乙"])

    assert len(out) == 1


def test_different_positions_of_the_same_pair_are_kept(monkeypatch):
    """同一对人物在不同句子里的互动是多条独立证据，不能被合并。"""
    extractor = RelationshipExtractor()
    a = _relation(evidences=[Evidence(span=(0, 10), quote="第一句。")])
    b = _relation(evidences=[Evidence(span=(50, 60), quote="第二句。")])
    monkeypatch.setattr(extractor, "extract_relations", lambda text, chars: [a, b])

    out = extractor.extract_relations_with_sentiment("任意文本", ["甲", "乙"])

    assert len(out) == 2
    assert [rel.evidence[0].span for rel in out] == [(0, 10), (50, 60)]


def test_empty_character_set_explains_the_empty_graph():
    """人物真的找不到时，必须说清「空图不代表原文没人物」。

    注意：这里不能用含「李光头/宋钢」的句子——本地自动发现会把它们捞出来，
    于是根本不会走到"空"这条分支。要测的是**发现也没找到**的情形。
    """
    document = parse_document("他们走了。他们说，走吧。他们都走了。")
    result = run_document(document, RunConfig(pipeline=NarrativePipeline(), verbose=False))

    assert result.characters == []
    assert result.relations == []
    assert result.analysis_notes, "空关系图必须带一条人能读懂的说明"
    note = " ".join(result.analysis_notes)
    assert "没有识别到人物" in note
    assert "不代表" in note, "要明确区分「没算出来」和「本来就没有」"


def test_with_characters_there_is_no_such_note():
    document = parse_document("李光头说，宋钢你回去吧。宋钢说，我不回去。")
    result = run_document(
        document,
        RunConfig(pipeline=NarrativePipeline(character_names=["李光头", "宋钢"]), verbose=False),
    )
    assert result.characters
    assert not any("没有识别到人物" in n for n in result.analysis_notes)


def test_epub_runner_reads_spine_order(tmp_path):
    """scripts_run_epub 的 EPUB 抽取：按 spine 顺序、去掉标签、保留中文。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_epub", Path(__file__).resolve().parents[1] / "scripts_run_epub.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    epub = tmp_path / "book.epub"
    with zipfile.ZipFile(epub, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("content.opf", (
            '<?xml version="1.0"?><package><manifest>'
            '<item href="c2.xhtml" id="i2" media-type="application/xhtml+xml"/>'
            '<item href="c1.xhtml" id="i1" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="i1"/><itemref idref="i2"/></spine></package>'))
        z.writestr("c1.xhtml", "<html><body><p>第一章</p><p>李光头来了。</p></body></html>")
        z.writestr("c2.xhtml", "<html><body><p>第二章</p><p>宋钢走了。</p></body></html>")

    text = module.epub_to_text(epub)

    assert text.index("第一章") < text.index("第二章"), "必须按 spine 顺序，而不是文件名顺序"
    assert "李光头来了。" in text and "<p>" not in text
