"""《遮天》实测：自动抽人物 + 人工纠正表，量化"垃圾节点"对关系图的影响。

用法：python scripts_run_zhetian.py [--max-chars N]
产出：out/zhetian_compare.json

默认**不截断**全文：1.2M 字那种截断是实验口子，必须显式传 --max-chars，
而且截断位置会写进输出 JSON（truncated_at），免得结论被悄悄截短的样本污染。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.base.document import parse_document
from src.base.entity_extract import collect_stats, pick_characters
from src.pipeline import NarrativePipeline, RunConfig, run_document

SRC = Path("data/遮天/遮天_utf8.txt")
OUT = Path("out")

# 自动抽取后仍混进来的高频非人物词（人工过一眼正文就能确认）
ZT_BAN = {
    "冷笑", "闻言", "巴掌", "光辉", "生辉", "小镇", "玄奥", "森森", "瑞彩", "宝杵",
    "向前走", "师兄", "老伯", "尼姑", "长青", "文昌", "怀远", "大胡子", "古怪",
    "古老", "金光", "光芒", "众人", "姬家", "姜家", "雷音寺", "金翅小鹏",
}


def load_text(max_chars: int | None = None) -> tuple[str, int | None]:
    """读全文；只有显式给了 max_chars 才截断，并返回截断位置（None = 没截断）。"""
    raw = SRC.read_text("utf-8")
    if max_chars is not None and len(raw) > max_chars:
        return raw[:max_chars], max_chars
    return raw, None


def run(characters: list[str], text: str, label: str, truncated_at: int | None = None) -> dict:
    t0 = time.time()
    pipe = NarrativePipeline(strict_dict_mode=True, character_names=characters)
    document = parse_document(text)
    r = run_document(document, RunConfig(pipeline=pipe, book="遮天", verbose=False))
    elapsed = time.time() - t0
    types = Counter(x.type for x in r.relations)
    junk = set(characters) - set(characters)  # placeholder
    return {
        "label": label,
        "truncated_at": truncated_at,          # None = 全文；否则=只分析了前 N 个字符
        "sample_chars": len(text),
        "num_chapters": document.num_chapters,
        "num_paragraphs": len(document.paragraphs),
        "input_mode": r.input_mode,
        "elapsed_s": round(elapsed, 1),
        "n_characters": len(r.characters),
        "characters": r.characters,
        "n_relations": len(r.relations),
        "relation_types": dict(types),
        "evidence_ratio": round(
            sum(1 for x in r.relations if (x.context_snippet or "").strip()) / max(1, len(r.relations)), 3
        ),
        "density": round(r.network_analysis.density, 4),
        "main_character": r.network_analysis.main_character,
        "role_dist": dict(Counter(p.role_in_story for p in r.profiles)),
        "top_relations": [
            {"source": x.source, "type": x.type, "target": x.target,
             "evidence": (x.context_snippet or "")[:45]}
            for x in r.relations[:12]
        ],
        "_junk": sorted(junk),
    }


def pollution(relations: list[dict], junk: set[str]) -> float:
    if not relations:
        return 0.0
    hit = sum(1 for r in relations if r["source"] in junk or r["target"] in junk)
    return hit / len(relations)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="《遮天》关系图实测（默认分析全文）")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="只分析前 N 个字符（实验用；默认不截断，截断位置会记进输出 JSON）",
    )
    args = parser.parse_args(argv)

    text, truncated_at = load_text(args.max_chars)
    note = f"（已按 --max-chars={truncated_at:,} 截断）" if truncated_at else "（未截断）"
    print(f"[i] 样本 {len(text):,} 字{note}")

    stats = collect_stats(text)
    auto = pick_characters(stats, book="遮天", min_mentions=30, min_speech=3)
    clean = [n for n in auto if n not in ZT_BAN]
    print(f"[i] 自动 {len(auto)} 人 → 清洗后 {len(clean)} 人")

    res_auto = run(auto, text, "auto", truncated_at)
    res_clean = run(clean, text, "cleaned", truncated_at)

    for res, junk in ((res_auto, ZT_BAN), (res_clean, set())):
        res["junk_edges"] = pollution(res["top_relations"], junk) if junk else 0.0

    print(f"\n{'口径':8s} {'人物':>4s} {'关系':>5s} {'垃圾边(抽样)':>10s} {'密度':>7s} {'主角':>6s}")
    for res, junk in ((res_auto, ZT_BAN), (res_clean, set())):
        j = pollution(res["top_relations"], junk) if junk else 0.0
        print(f"{res['label']:8s} {res['n_characters']:>4d} {res['n_relations']:>5d} "
              f"{j:>9.0%} {res['density']:>7.3f} {res['main_character']}")

    print("\n清洗后的边（前 10）：")
    for r in res_clean["top_relations"]:
        print(f"  {r['source']} →[{r['type']}]→ {r['target']}  «{r['evidence']}»")

    (OUT / "zhetian_compare.json").write_text(
        json.dumps({"auto": res_auto, "cleaned": res_clean, "ban": sorted(ZT_BAN),
                    "truncated_at": truncated_at},
                   ensure_ascii=False, indent=1), "utf-8")
    print("\n已写出 out/zhetian_compare.json")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
