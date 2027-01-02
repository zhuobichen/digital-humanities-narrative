# -*- coding: utf-8 -*-
"""关系弧线：给定两个人，看他们的关系在全书里怎么变（证据优先，不下结论）。

用法::

    python scripts_relation_arc.py 书.epub --chars 李光头,宋钢,林红 --pair 李光头,宋钢
    python scripts_relation_arc.py 书.txt --chars-file names.txt --pair 甲,乙 --bins 12

为什么需要它
------------
现在的关系抽取是**逐句共现 + 动词词表**，它给不出「这两个人后来闹翻了」这种结论
（类型判据只在 33% 的边上命中，还有第三方施事的误判）。但把这条边按全书位置分箱后，
**密度曲线 + 每箱的类型分布 + 原句**足以让人一眼看出「什么时候开始疏远/冲突」——
这就是这个工具现在的正确用法：**给证据，不下结论**。

输出：
- 每箱：证据条数、主导类型、冲突类记录数
- 冲突信号候选：hostile 记录的原句（明确标注是候选，可能含误判）
- 全程不写任何「结论」，只给可复核的原文
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.base.document import parse_document  # noqa: E402
from src.pipeline import NarrativePipeline, RunConfig, run_document  # noqa: E402

CONFLICT_TYPES = {"hostile", "conflict"}


def main() -> int:
    ap = argparse.ArgumentParser(description="关系弧线（证据优先）")
    ap.add_argument("book", type=Path)
    ap.add_argument("--chars", default="", help="人物表，逗号分隔")
    ap.add_argument("--chars-file", type=Path)
    ap.add_argument("--pair", required=True, help="要看的一对，逗号分隔：甲,乙")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--samples", type=int, default=2, help="每箱打印几条原句")
    args = ap.parse_args()

    a, _, b = args.pair.partition(",")
    a, b = a.strip(), b.strip()
    if not a or not b:
        raise SystemExit("--pair 需要「甲,乙」")

    raw = args.book.read_text(encoding="utf-8", errors="replace")
    names = [n.strip() for n in args.chars.split(",") if n.strip()]
    if args.chars_file:
        names += [line.strip() for line in args.chars_file.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    names = list(dict.fromkeys(names + [a, b]))

    document = parse_document(raw)
    result = run_document(
        document, RunConfig(pipeline=NarrativePipeline(character_names=names), verbose=False))
    n = len(raw)

    records = [r for r in (list(result.relations) + list(result.relations_excluded or []))
               if {r.source, r.target} == {a, b}]
    if not records:
        print(f"{a} ↔ {b}：没有抽到任何关系记录（可能是人名没被识别，或两人从不共现）")
        print("提示：用 --chars 明确给出人物表；两个人是否同场，取决于句内共现。")
        return 0

    evidence = [e for r in records for e in (getattr(r, "evidence", None) or [])]
    print(f"原文 {n} 字 | {a} ↔ {b}：{len(records)} 条记录、{len(evidence)} 条证据 "
          f"（其中被情态挡下的 {sum(1 for r in records if r in (result.relations_excluded or []))} 条）")
    print("类型分布:", ", ".join(f"{t} {c}" for t, c in Counter(r.type for r in records).most_common()))

    span = max(1, n // args.bins)
    print(f"\n按位置分 {args.bins} 段（每段约 {span} 字）：")
    print(f"{'段':>4}{'区间':>18}{'证据':>6}{'冲突类':>8}  主导类型")
    for i in range(args.bins):
        lo, hi = i * span, min(n, (i + 1) * span)
        in_bin = [e for e in evidence if e.span and lo <= e.span[0] < hi]
        types = Counter(r.type for r in records
                        if any(e.span and lo <= e.span[0] < hi for e in (r.evidence or [])))
        conflict = sum(types[t] for t in CONFLICT_TYPES)
        top = types.most_common(1)[0][0] if types else "-"
        print(f"{i+1:>4}{f'{lo}–{hi}':>18}{len(in_bin):>6}{conflict:>8}  {top}")
        for e in in_bin[:args.samples]:
            print(f"      「{(e.quote or '')[:52]}」")

    hostile = [r for r in records if r.type in CONFLICT_TYPES]
    if hostile:
        print(f"\n冲突信号候选（{len(hostile)} 条，**未核实**，类型靠动词词表，可能把第三方施事算进来）：")
        seen: set[str] = set()
        for r in hostile:
            for e in (r.evidence or []):
                quote = e.quote or ""
                if quote in seen:
                    continue
                seen.add(quote)
                print(f"  [{r.source}→{r.target}] 「{quote[:56]}」")
    print("\n注意：这些是**证据**，不是结论。哪一段真的在闹矛盾，要你自己读这几句判断。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
