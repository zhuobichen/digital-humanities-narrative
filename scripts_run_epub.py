# -*- coding: utf-8 -*-
"""拿一本 EPUB/TXT 当样本跑一遍流水线：先看它到底抽出什么，再谈怎么改。

用法::

    python scripts_run_epub.py 书.epub --chars 李光头,宋钢,林红 --out out.json
    python scripts_run_epub.py 书.txt  --chars-file names.txt

为什么要有这个脚本：之前的实验脚本（``scripts_run_zhetian.py``）绑死在《遮天》
那一份数据和一条截断逻辑上，换一本书就得改代码；120 万字的书也太慢，不适合
当日常样本。这里把「EPUB → 正文 → parse_document → run_document → 统计」做成
通用入口，样本书随便换（书本身不进仓库）。

输出（人读）：

- 规模：字符数 / 章 / 段 / 句，以及解析与分析的耗时
- 结果：人物数、事件数与情态分布、关系条数与被排除数
- 可用性提示（``analysis_notes``）：没人物表也没 NER 后端时会明确说
  「关系图为空不代表原文没有人物」，而不是给一张空图让人误会
- 证据抽检：验证 ``原文[span] == quote``，并随机抽几条打印原句

``--chars`` 建议给：没装 spaCy 中文模型时，词典是唯一的人物来源；不给就是空。
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.base.document import parse_document  # noqa: E402
from src.pipeline import NarrativePipeline, RunConfig, run_document  # noqa: E402


def _attrs(tag: str) -> dict:
    return dict(re.findall(r'([\w:-]+)\s*=\s*"([^"]*)"', tag))


def epub_to_text(path: Path) -> str:
    """按 spine 顺序把 EPUB 正文拼成纯文本（不依赖第三方库）。"""
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    opf_name = next((n for n in z.namelist() if n.endswith(".opf")), None)
    if opf_name is None:
        raise SystemExit("EPUB 里找不到 .opf 清单")
    opf = z.read(opf_name).decode("utf-8", "replace")

    manifest: dict[str, str] = {}
    for m in re.finditer(r"<item\b[^>]*>", opf):
        a = _attrs(m.group(0))
        if "id" in a and "href" in a:
            manifest[a["id"]] = a["href"]
    spine = [_attrs(m.group(0)).get("idref") for m in re.finditer(r"<itemref\b[^>]*>", opf)]
    order = [manifest[i] for i in spine if i in manifest] or [
        n for n in sorted(names) if n.lower().endswith((".html", ".xhtml", ".htm"))
    ]

    def text_of(markup: str) -> str:
        t = re.sub(r"(?is)<(script|style).*?</\1>", " ", markup)
        t = re.sub(r"(?i)<br\s*/?>", "\n", t)
        t = re.sub(r"(?i)</(p|div|h[1-6]|li|tr)>", "\n", t)
        t = re.sub(r"(?s)<[^>]+>", "", t)
        t = html.unescape(t).replace("\u00a0", " ").replace("\u3000", " ")
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()

    parts = [text_of(z.read(h).decode("utf-8", "replace")) for h in order if h in names]
    return "\n\n".join(p for p in parts if p)


def main() -> int:
    ap = argparse.ArgumentParser(description="跑一本 EPUB/TXT，看流水线抽出什么")
    ap.add_argument("book", type=Path, help="EPUB 或 TXT")
    ap.add_argument("--chars", default="", help="人物表，逗号分隔；不装 spaCy 中文模型时必须给")
    ap.add_argument("--chars-file", type=Path, help="人物表文件（一行一个名字）")
    ap.add_argument("--book-name", default="", help="作品名（决定作品专属停用表与 RAG 来源标注）")
    ap.add_argument("--out", type=Path, help="把结果摘要写到这个 JSON")
    ap.add_argument("--sample", type=int, default=6, help="证据抽检几条关系，默认 6")
    args = ap.parse_args()

    raw = epub_to_text(args.book) if args.book.suffix.lower() == ".epub" else args.book.read_text(
        encoding="utf-8", errors="replace")
    if not raw.strip():
        raise SystemExit("正文是空的：EPUB 结构可能不标准，先换一本或用 TXT")

    names: list[str] = []
    if args.chars:
        names += [n.strip() for n in args.chars.split(",") if n.strip()]
    if args.chars_file:
        names += [line.strip() for line in args.chars_file.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    names = list(dict.fromkeys(names))

    t0 = time.time()
    document = parse_document(raw)
    t_parse = time.time() - t0

    t1 = time.time()
    result = run_document(
        document,
        RunConfig(pipeline=NarrativePipeline(character_names=names or None),
                  book=args.book_name, verbose=False),
    )
    t_run = time.time() - t1

    print(f"正文 {len(raw)} 字符 | 章 {len(document.chapters)} | 段 {len(document.paragraphs)} "
          f"| 句 {len(document.sentences)}")
    print(f"解析 {t_parse:.2f}s | 分析 {t_run:.1f}s")
    print(f"人物 {len(result.characters)}: {result.characters[:12]}")
    print(f"事件 {len(result.events)} | 情态 {dict(Counter(e.modality for e in result.events))}")
    print(f"关系 {len(result.relations)} | 因情态排除 {len(result.relations_excluded or [])}")
    for note in result.analysis_notes:
        print(f"!! {note}")

    checked = bad = 0
    for rel in result.relations:
        for ev in (getattr(rel, "evidence", None) or []):
            checked += 1
            if ev.span is None or raw[ev.span[0]:ev.span[1]] != ev.quote:
                bad += 1
    print(f"证据 {checked} 条 | 回切失败 {bad} 条")

    top = sorted(result.relations, key=lambda r: len(getattr(r, "evidence", None) or []), reverse=True)
    print("\n关系 Top 10（证据数 | 主体 -> 类型 -> 客体）")
    for rel in top[:10]:
        print(f"  {len(getattr(rel, 'evidence', None) or []):3d}  {rel.source} ->{rel.type}-> {rel.target}")

    for rel in (random.sample(top, min(args.sample, len(top))) if top else []):
        ev = (getattr(rel, "evidence", None) or [None])[0]
        if ev is None:
            continue
        seg = raw[ev.span[0]:ev.span[1]] if ev.span else ""
        print(f"  抽检 {rel.source}->{rel.target}: 「{seg[:36]}」一致={seg == ev.quote}")

    if args.out:
        payload = {
            "book": str(args.book),
            "chars": result.characters,
            "scale": {
                "characters": len(raw), "chapters": len(document.chapters),
                "paragraphs": len(document.paragraphs), "sentences": len(document.sentences),
            },
            "timing": {"parse": round(t_parse, 2), "analyze": round(t_run, 1)},
            "events": len(result.events),
            "modality_counts": dict(Counter(e.modality for e in result.events)),
            "relations": len(result.relations),
            "relations_excluded": len(result.relations_excluded or []),
            "evidence_checked": checked,
            "evidence_bad": bad,
            "analysis_notes": result.analysis_notes,
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n摘要已写入 {args.out}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
