"""文档解析的坐标契约：raw[start:end] 必须切回原文，且下标是码点不是 UTF-16。

覆盖三件事：
1. 章/段/句每层坐标都能回切原文，且左闭右开；
2. 含 emoji（UTF-16 里占 2 个单元）时下标仍是码点下标；
3. 没有标题时归一个匿名章（title=""），但段落数不受影响、不会缩成一段。
"""

from src.base.document import (
    Document,
    DocumentOptions,
    parse_document,
    split_sentences,
)
from src.pipeline import NarrativePipeline, RunConfig, run_document


SAMPLE = """第一章 起风了

张三推门进来，屋里没人。他喊了一声：“有人吗？”
李四从里屋出来，手里端着一碗汤。

第二章 夜

烛火摇了三下。
"""


def test_every_node_slices_back_to_original_text():
    document = parse_document(SAMPLE)

    assert document.chapters
    for chapter in document.chapters:
        assert document.raw[chapter.start:chapter.end] == document.raw[chapter.span[0]:chapter.span[1]]
        assert 0 <= chapter.start < chapter.end <= len(document.raw)
        assert chapter.title_span is not None
        assert document.raw[chapter.title_span[0]:chapter.title_span[1]] == chapter.title
        for paragraph in chapter.paragraphs:
            assert document.raw[paragraph.start:paragraph.end] == paragraph.text
            assert paragraph.start < paragraph.end
            for sentence in paragraph.sentences:
                assert document.raw[sentence.start:sentence.end] == sentence.text
                # 句坐标落在所属段内，且左闭右开
                assert paragraph.start <= sentence.start < sentence.end <= paragraph.end


def test_offsets_are_code_points_not_utf16():
    raw = "🐉🐉\n张三救了李四。"
    document = parse_document(raw)
    sentence = next(s for s in document.sentences if "张三" in s.text)

    assert sentence.text == "张三救了李四。"
    assert sentence.start == raw.index("张三")                       # 码点下标
    utf16_offset = len(raw[:sentence.start].encode("utf-16-le")) // 2
    assert sentence.start != utf16_offset                            # 不是 UTF-16 下标
    assert raw[sentence.start:sentence.end] == sentence.text


def test_headingless_document_gets_single_anonymous_chapter_but_keeps_all_paragraphs():
    raw = "刘备。\n\n张飞。\n关羽。"
    document = parse_document(raw)

    assert len(document.chapters) == 1
    assert document.chapters[0].title == ""          # 匿名章
    assert document.chapters[0].title_span is None
    # 短行各自成段，不许被并成"整篇一段"
    assert document.paragraph_texts() == ["刘备。", "张飞。", "关羽。"]


def test_chapter_headings_are_detected_and_bounded():
    document = parse_document(SAMPLE)

    assert [c.title for c in document.chapters] == ["第一章 起风了", "第二章 夜"]
    assert document.num_chapters == 2
    assert len(document.chapters[0].paragraphs) == 2
    assert len(document.chapters[1].paragraphs) == 1
    assert document.chapters[0].start < document.chapters[1].start


def test_unpunctuated_paragraph_is_kept_whole_instead_of_raising():
    raw = "这一段没有任何句末标点 整段都是内容"
    document = parse_document(raw)
    paragraph = document.paragraphs[0]

    assert len(paragraph.sentences) == 1
    assert paragraph.sentences[0].text == raw
    assert document.raw[paragraph.sentences[0].start:paragraph.sentences[0].end] == raw


def test_sentence_spans_cover_every_non_space_char_of_the_paragraph():
    document = parse_document(SAMPLE)
    for paragraph in document.paragraphs:
        covered = set()
        for sentence in paragraph.sentences:
            covered.update(range(sentence.start, sentence.end))
        inside = {
            index for index in range(paragraph.start, paragraph.end)
            if not document.raw[index].isspace()
        }
        assert inside <= covered, "段内非空白字符都要落在某个句子里"


def test_sentence_splitter_keeps_closing_quotes_with_the_sentence():
    sentences = split_sentences("他说：「走。」然后转身。")
    assert sentences == ["他说：「走。」", "然后转身。"]


def test_empty_text_parses_to_empty_document_without_raising():
    document = parse_document("   \n\n  ")
    assert isinstance(document, Document)
    assert document.chapters == ()
    assert document.paragraphs == ()


def test_headings_can_be_disabled():
    document = parse_document(SAMPLE, DocumentOptions(detect_headings=False))
    assert len(document.chapters) == 1
    assert document.chapters[0].title == ""
    assert "第一章 起风了" in document.paragraph_texts()


def test_run_document_marks_document_source_and_records_real_spans():
    document = parse_document(SAMPLE)
    pipeline = NarrativePipeline(strict_dict_mode=True, character_names=["张三", "李四"])
    result = run_document(document, RunConfig(pipeline=pipeline, book="test", verbose=False))

    assert result.input_mode == "document"
    assert result.num_chapters == document.num_chapters
    assert len(result.chunk_spans) == len(document.paragraphs) == result.num_texts
    for span, paragraph in zip(result.chunk_spans, document.paragraphs):
        assert list(paragraph.span) == span
        assert document.raw[span[0]:span[1]] == paragraph.text


def test_run_texts_marks_segmented_input_and_never_fakes_spans():
    pipeline = NarrativePipeline(strict_dict_mode=True, character_names=["张三"])
    result = pipeline.run(["张三走了。", "李四来了。"], book="test", verbose=False)

    assert result.input_mode == "segmented"
    assert result.chunk_spans == [None, None]
    assert result.num_chapters == 0
    assert "已分段输入" in result.source_note
