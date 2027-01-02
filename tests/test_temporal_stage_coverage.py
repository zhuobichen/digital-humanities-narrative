"""时间切片（temporal graph）回归：不许丢块，末帧必须等于全图。

旧实现用 `chunk_size = n // 10` 的固定步长切段，n 不是 10 的整数倍时尾部块
被静默丢掉（n=19 只走前 10 块、n=11 走前 10 块、n=21 走前 20 块），进度条却
照样到 100%。这里的用例锁三件事：
1. 每块恰好落在一个阶段里；
2. 末帧的节点集/边集等于用同一批 relations 构建的全图；
3. 只有最后一个阶段能报 100%。
"""

import re
from functools import lru_cache

import pytest

from src.character.profiler import CharacterProfiler
from src.models import Relation
from src.narrative.generator import NarrativeGenerator
from src.network.graph import CharacterNetworkBuilder
from src.pipeline import NarrativePipeline, stage_slices


class OneRelationPerChunk:
    """每个文本块只产 1 条关系：端点按块号区分，边数正好等于被纳入的块数。"""

    def extract_relations_with_sentiment(self, text, characters):
        chunk = int(re.search(r"第(\d+)块", text).group(1))
        return [Relation(source=f"人物{chunk}", target="张三", type="互动", context_snippet=text)]


@lru_cache(maxsize=None)
def _run(n: int):
    """跑一次真实流水线（缓存：同一 n 只跑一次，段数/末帧都在结果里）。"""
    texts = [f"第{i}块 张三出现了。" for i in range(n)]
    pipeline = NarrativePipeline(
        relation_extractor=OneRelationPerChunk(),
        profiler=CharacterProfiler(),
        narrative_generator=NarrativeGenerator(),
        strict_dict_mode=True,
        character_names=["张三"],
    )
    return pipeline.run(texts, verbose=False)


def _links(graph_data: dict) -> list[dict]:
    """networkx 3.4+ 把 node_link_data 的 links 改名成 edges，两种都认。"""
    return graph_data.get("links") or graph_data.get("edges") or []


def _node_ids(graph_data: dict) -> set[str]:
    return {(node.get("id") or node.get("name")) for node in graph_data["nodes"]}


@pytest.mark.parametrize("n", [0, 1, 9, 10, 11, 19, 21])
def test_every_chunk_lands_in_exactly_one_stage(n):
    slices = stage_slices(list(range(n)))
    flattened = [index for stage in slices for index in stage]

    assert sorted(flattened) == list(range(n))          # 每块出现且只出现一次
    assert len(flattened) == len(set(flattened))        # 没有重复纳入
    assert all(stage for stage in slices)               # 没有空段
    if n == 0:
        assert slices == []
    else:
        assert len(slices) == min(n, 10)                # 段数不超过渲染上限
        assert slices[-1][-1] == n - 1                  # 末段一定覆盖最后一帧


@pytest.mark.parametrize("n", [19, 11, 21])
def test_last_frame_equals_full_graph(n):
    result = _run(n)
    frames = result.network_analysis.temporal_graphs
    assert frames, "有 chunk_index 就应该产出时间轴帧"

    full = CharacterNetworkBuilder().build_network(list(result.relations), set_as_current=False)
    last = frames[-1]["graph_data"]

    assert _node_ids(last) == set(full.nodes())
    assert {frozenset((link["source"], link["target"])) for link in _links(last)} == {
        frozenset(edge) for edge in full.edges()
    }


@pytest.mark.parametrize("n", [19, 11, 21])
def test_progress_reaches_100_only_on_last_stage(n):
    frames = _run(n).network_analysis.temporal_graphs
    assert frames[-1]["progress_percent"] == 100
    assert all(frame["progress_percent"] < 100 for frame in frames[:-1])
