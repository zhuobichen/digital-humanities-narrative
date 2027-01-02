# -*- coding: utf-8 -*-
"""难例集评测：120 条（20 类 × 6），只报基线，不当门禁。

用法::

    python scripts_eval_hard_cases.py            # 人读报表
    python scripts_eval_hard_cases.py --json out.json
    python scripts_eval_hard_cases.py -v         # 打印每条失败原因

**为什么是"报表"而不是"必须全绿"的测试**：现在的实现离句法级还远（被动/把字句
只认一部分、双重否定当否定、长程共指没有），把 120 条钉成测试只会让人把断言放宽到
失去意义。它的用途是：改关系抽取/情态规则前后各跑一次，**看哪几类涨了、哪几类退步**。

用例与金标准在 `tests/fixtures/hard_cases.json`；生成脚本 `scripts_build_hard_cases.py`
（一次生成后手改 JSON 即可，重跑脚本会覆盖）。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.base.document import parse_document  # noqa: E402
from src.pipeline import NarrativePipeline, RunConfig, run_document  # noqa: E402


def _asserted_relations(result):
    return [r for r in result.relations if getattr(r, "modality", "asserted") == "asserted"]


def _modalities(result):
    """这个用例里所有动作相关的情态（事件 + 关系的证据）。"""
    out = {e.modality for e in result.events}
    for rel in list(result.relations) + list(result.relations_excluded or []):
        out.add(getattr(rel, "modality", "asserted"))
    return out


def _run(text: str, chars, book: str, anchor: bool):
    # 锚点从构造函数进（`NarrativePipeline(base_time=...)`），不是事后改属性：
    # 构造时就把基准交给 TimelineExtractor，才是对外承诺的那个用法。
    pipeline = NarrativePipeline(
        character_names=chars or None,
        base_time=datetime(2000, 12, 31, 20, 0) if anchor else None,
    )
    document = parse_document(text)
    return run_document(document, RunConfig(pipeline=pipeline, book=book, verbose=False))


def check(case: dict, result) -> list[str]:
    """返回失败原因列表；空列表 = 该条通过。"""
    exp = case["expect"]
    fails: list[str] = []

    if exp.get("chars_include"):
        missing = [n for n in exp["chars_include"] if n not in result.characters]
        if missing:
            fails.append(f"人物缺 {missing}（实得 {result.characters[:8]}）")
    if exp.get("chars_exclude"):
        bad = [n for n in exp["chars_exclude"] if n in result.characters]
        if bad:
            fails.append(f"人物多出 {bad}")

    if exp.get("modality_in"):
        got = _modalities(result)
        if not got & set(exp["modality_in"]):
            fails.append(f"情态不符：期望 {exp['modality_in']}，实得 {sorted(got)}")

    rel_exp = exp.get("relation")
    if rel_exp:
        asserted = _asserted_relations(result)
        hit = [
            r for r in asserted
            if r.source == rel_exp["source"] and r.target == rel_exp["target"]
        ]
        if not hit and not rel_exp.get("direction"):
            hit = [r for r in asserted
                   if {r.source, r.target} == {rel_exp["source"], rel_exp["target"]}]
        if not hit:
            fails.append(f"缺关系 {rel_exp['source']}→{rel_exp['target']}"
                         f"（实得 {[(r.source, r.target) for r in asserted][:5]}）")

    men = exp.get("mentions")
    if men:
        pairs = []
        for rel in list(result.relations) + list(result.relations_excluded or []):
            for ev in (getattr(rel, "evidence", None) or []):
                for m in (getattr(ev, "mentions", None) or []):
                    pairs.append((m.raw_name, m.canonical_name))
        for ev in result.events:
            for m in (getattr(ev, "mentions", None) or []):
                pairs.append((m.raw_name, m.canonical_name))
        if not any(raw == men["raw"] and canon == men["canonical"] for raw, canon in pairs):
            fails.append(f"提及映射缺 {men['raw']}→{men['canonical']}（实得 {sorted(set(pairs))[:5]}）")

    if exp.get("time_null"):
        stamps = [e.time.timestamp for e in result.events if getattr(e, "time", None)]
        stamps = [s for s in stamps if s is not None]
        if stamps:
            fails.append(f"无锚点却折算出时间戳 {stamps[:2]}（应保留相对表达）")
    if exp.get("time_anchored"):
        stamps = [e.time.timestamp for e in result.events if getattr(e, "time", None)]
        if not any(s is not None for s in stamps):
            fails.append("给了锚点却没有折算成时间戳")

    if exp.get("min_asserted_events"):
        n = len([e for e in result.events if e.modality == "asserted"])
        if n < exp["min_asserted_events"]:
            fails.append(f"asserted 事件只有 {n} 条（期望 ≥{exp['min_asserted_events']}）")

    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="难例集基线评测")
    ap.add_argument("--json", type=Path, help="把结果写到这个文件")
    ap.add_argument("-v", "--verbose", action="store_true", help="打印每条失败原因")
    ap.add_argument("--cases", type=Path, default=ROOT / "tests" / "fixtures" / "hard_cases.json")
    args = ap.parse_args()

    data = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = data["cases"]

    per_cat_total = Counter()
    per_cat_pass = Counter()
    failures: list[tuple[str, str, list[str]]] = []

    for case in cases:
        cat = case["category"]
        per_cat_total[cat] += 1
        try:
            result = _run(case["text"], case.get("chars") or [], case.get("book", ""),
                          bool(case["expect"].get("time_anchored")))
            fails = check(case, result)
        except Exception as exc:  # 单条崩溃不该让整张报表断掉
            fails = [f"异常：{exc.__class__.__name__}: {exc}"]
        if fails:
            failures.append((cat, case["id"], fails))
        else:
            per_cat_pass[cat] += 1

    print(f"难例集 v{data.get('version', 1)}：{len(cases)} 条 / {len(per_cat_total)} 类\n")
    print(f"{'类别':<16}{'通过':>6}{'总数':>6}{'通过率':>8}")
    for cat, total in per_cat_total.items():
        p = per_cat_pass[cat]
        print(f"{cat:<16}{p:>6}{total:>6}{p / total:>8.0%}")

    total = sum(per_cat_total.values())
    passed = sum(per_cat_pass.values())
    print(f"\n合计 {passed}/{total} = {passed / total:.0%}")

    if args.verbose and failures:
        print("\n失败明细：")
        for cat, cid, fails in failures:
            print(f"  [{cat}] #{cid}")
            for f in fails:
                print(f"     - {f}")

    if args.json:
        payload = {
            "version": data.get("version", 1),
            "total": total,
            "passed": passed,
            "by_category": {
                cat: {"passed": per_cat_pass[cat], "total": per_cat_total[cat]}
                for cat in per_cat_total
            },
            "failures": [
                {"category": cat, "id": cid, "reasons": fails} for cat, cid, fails in failures
            ],
        }
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报表已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
