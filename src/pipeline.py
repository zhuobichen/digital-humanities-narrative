"""数字人文叙事分析流水线

将所有模块串联为端到端分析流程。
"""

from typing import Any, Optional, Dict
from dataclasses import dataclass
from datetime import datetime

from .base import NamedEntityRecognizer, CharacterAliasResolver, ChineseTextProcessor
from .base.alias_rules import build_explicit_mapping, merge_into_canonical
from .base.document import Document
from .base.entity_filter import filter_persons
from .base.identity_claims import find_identity_claims
from .base.modality import ASSERTED, count_modalities, filter_asserted
from .base.offset_map import apply_aliases
from .network import RelationshipExtractor, LLMRelationshipExtractor, CharacterNetworkBuilder, NetworkVisualizer
from .plot import TimelineExtractor, CausalChainAnalyzer
from .character import CharacterProfiler, LLMCharacterProfiler, RelationshipDynamicsAnalyzer
from .narrative import DestinyPredictor, NarrativeGenerator, LLMNarrativeGenerator
from .models import Mention, NarrativeAnalysisResult, DestinyPrediction

# 时间轴演化最多切多少段（前端渲染上限，不是"数据截断"）
MAX_TEMPORAL_STAGES = 10


def stage_slices(sorted_indices: list[int], max_stages: int = MAX_TEMPORAL_STAGES) -> list[list[int]]:
    """把按时间排好序的块索引切成最多 max_stages 段（比例边界）。

    旧写法是 `chunk_size = n // 10` 的固定步长：n 不是 10 的整数倍时尾部块被丢掉
    ——n=19 只纳入前 10 块、n=11 只纳入前 10 块、n=21 只纳入前 20 块——但进度条照样
    走到 100%，末帧并不是全图。

    这里改成比例边界：k = min(n, max_stages)，第 i 段取
    `sorted_indices[i*n//k : (i+1)*n//k]`。最后一段右端恰好是 n，
    所以末帧一定等于用全部 relations 构建的全图；k=0 时返回空列表。

    Args:
        sorted_indices: 有序的块索引（chunk_index）
        max_stages: 最多切几段

    Returns:
        每段的块索引列表；各段并起来是原列表的一个划分（无重无漏，无空段）。
    """
    n = len(sorted_indices)
    k = min(n, max_stages)
    if k <= 0:
        return []
    return [list(sorted_indices[i * n // k : (i + 1) * n // k]) for i in range(k)]


class NarrativePipeline:
    """数字人文叙事分析流水线

    端到端处理流程：
    0. 简繁转换 → 1. 人物识别 → 2. 别名合并 → 3. 关系抽取 → 4. 网络构建
    → 5. 时间线提取 → 6. 因果分析 → 7. 人物刻画
    → 8. 关系动态 → 9. 命运预测 → 10. 故事生成

    情态门（默认开）：关系/事件都带 ``modality``，网络图、时间轴图谱、因果链、
    叙事弧、命运预测这些"基于已发生"的计算默认只吃 ``asserted``；
    被挡下的关系进 ``relations_excluded``、事件仍全量留在 ``events`` 里，
    用 ``include_non_asserted=True`` 可以退回"全都算已发生"的旧行为。
    """

    def __init__(
        self,
        relation_extractor=None,
        profiler=None,
        narrative_generator=None,
        ner_backend: str = "spacy",
        base_time: Optional[datetime] = None,
        character_names: Optional[list[str]] = None,
        convert_traditional: bool = False,
        strict_dict_mode: bool = False,
        explicit_mapping: Optional[dict[str, list[str]]] = None,
        include_non_asserted: bool = False,
    ):
        """
        Args:
            relation_extractor: 注入的关系抽取器实例 (符合 BaseRelationshipExtractor 接口)
            profiler: 注入的人物画像器实例 (符合 BaseCharacterProfiler 接口)
            narrative_generator: 注入的叙事生成器实例 (符合 BaseNarrativeGenerator 接口)
            ner_backend: NER 后端 ("spacy" 或 "transformers")
            base_time: 时间线基准时间
            character_names: 自定义人物名称白名单
            convert_traditional: 是否做繁→简转换
            strict_dict_mode: 是否仅使用白名单词典提取人物
            explicit_mapping: 显式别名映射表
            include_non_asserted: 是否把条件/否定/转述/愿望也当成"已发生"参与计算
                （默认 False：只认 asserted）
        """
        # 依赖注入 (Dependency Injection)
        # 如果未提供实例，则默认使用基于规则/词频的实现
        self.relation_extractor = relation_extractor or RelationshipExtractor()
        self.profiler = profiler or CharacterProfiler()
        self.narrative_generator = narrative_generator or NarrativeGenerator()

        self.ner = NamedEntityRecognizer(
            backend=ner_backend,
            character_names=character_names,
            strict_dict_mode=strict_dict_mode,
        )
        self.alias_resolver = CharacterAliasResolver()
            
        self.network_builder = CharacterNetworkBuilder()
        self.visualizer = NetworkVisualizer()
        self.timeline_extractor = TimelineExtractor(base_time=base_time)
        self.text_processor = ChineseTextProcessor()
        self.convert_traditional = convert_traditional
        self.explicit_mapping = explicit_mapping
        # 情态门：默认只把 asserted（已发生）喂给"已发生"类计算
        self.include_non_asserted = include_non_asserted
        # 原文坐标上下文：(raw, chunk_spans)；由 run_document 用 with 语句临时设置
        self._coordinates: tuple[
            Optional[str], Optional[list[Optional[tuple[int, int]]]]
        ] = (None, None)
        # 书名用于挑选"非人物停用表"（卡塞尔这类地名/组织名不该进图谱）
        self.book = ""
        self.causal_analyzer = CausalChainAnalyzer()
        self.dynamics_analyzer = RelationshipDynamicsAnalyzer()
        self.destiny_predictor = DestinyPredictor()

    def set_coordinates(
        self,
        raw: Optional[str],
        chunk_spans: Optional[list[Optional[tuple[int, int]]]],
    ) -> None:
        """临时把「原文 + 每段在原文里的坐标」挂到下一次 run() 上。

        为什么用旁路而不是 ``run()`` 的参数：``run_document`` 必须保持
        ``pipeline.run(texts, book=..., verbose=...)`` 的调用形状（CLI/API 入口测试
        按这个形状断言 pipeline 被怎么调用），而坐标只对这一次运行有意义。
        用完必须 ``clear_coordinates()``（``run_document`` 用 try/finally 保证）。

        直接调用 ``run()`` 的人不必走这条路：显式传 ``raw=`` / ``chunk_spans=`` 更清楚。
        同一实例串行跑不会串味；并发跑同一实例会互相覆盖——API/CLI 现在都是每任务
        新建一个 pipeline 实例。
        """
        self._coordinates = (raw, chunk_spans)

    def clear_coordinates(self) -> None:
        """清掉 ``set_coordinates`` 挂的原文坐标。"""
        self._coordinates = (None, None)

    def run(
        self,
        texts: list[str],
        book: str = "",
        verbose: bool = True,
        include_non_asserted: Optional[bool] = None,
        raw: Optional[str] = None,
        chunk_spans: Optional[list[Optional[tuple[int, int]]]] = None,
    ) -> NarrativeAnalysisResult:
        """执行完整分析流水线（兼容入口：调用方已经分好段）

        这是"已分段输入"路径：拿到的是字符串列表，没有原文可回切，
        所以结果里 ``input_mode="segmented"``、``chunk_spans`` 全为 None，
        **不会**伪造原文坐标。带坐标的原文请先 ``parse_document`` 再用
        ``run_document(document, RunConfig(...))``。

        Args:
            texts: 文本列表（通常一段一行）
            book: 作品名（决定 RAG 来源标注与作品专属停用表）
            verbose: 是否打印进度
            include_non_asserted: 是否让条件/否定/转述/愿望也参与"已发生"类计算。
                None = 用实例上的默认值（默认 False，只认 asserted）
            raw: 原文（可选）。给了它 + chunk_spans，事件/关系证据就会带
                ``span``（原文码点坐标）与 ``quote``（原文切片）；不给就 span=None，
                不伪造坐标
            chunk_spans: 与 ``texts`` 等长，每段在 ``raw`` 里的 [start, end)；
                某段给 None 表示这段没有原文坐标

        Returns:
            完整的 NarrativeAnalysisResult 对象
        """
        include_non_asserted = (
            self.include_non_asserted if include_non_asserted is None else include_non_asserted
        )
        # ---- 原文坐标上下文 ----
        # run_document 用 ``with pipeline.coordinates(...)`` 把「原文 + 每段起点」递进来
        # （这样 pipeline.run 的调用形状不变）；直接调用 run() 的人也可以显式传
        # raw= / chunk_spans=。两者都没有 → 没有原文可回切，span 一律 None。
        context_raw, context_spans = self._coordinates
        source_raw = raw if raw is not None else context_raw
        source_spans = chunk_spans if chunk_spans is not None else context_spans
        coordinate_note = ""

        # ---- Phase 0: 文本预处理 ----
        converted_texts = texts
        if self.convert_traditional:
            if verbose:
                print("[Phase 0/5] 繁体→简体转换...")
            converted_texts = [self.text_processor.traditional_to_simplified(t) for t in texts]
        # 繁→简改了字符的话，段内局部下标就和原文对不上（坐标不可信）
        texts_unchanged = converted_texts == texts

        # ---- Phase 1: 基础提取 ----
        if verbose:
            print("[Phase 1/5] 人物识别与别名合并...")

        all_text = "\n".join(converted_texts)
        self.book = book
        raw_characters = self.ner.extract_characters(all_text)
        # 词典里混进的地名/组织名（如"卡塞尔"）不该进人物网络
        raw_characters = filter_persons(raw_characters, self.book)

        # 别名合并
        if self.explicit_mapping:
            alias_groups = [
                {"canonical_name": k, "aliases": v}
                for k, v in build_explicit_mapping(self.explicit_mapping).items()
            ]
            characters = merge_into_canonical(raw_characters, self.explicit_mapping)
        else:
            alias_groups = self.alias_resolver.resolve_aliases(all_text, raw_characters)
            characters = self.alias_resolver.merge_aliases(raw_characters, alias_groups)

        # 身份揭晓句（「原来阿禾就是林禾」）：字面上毫不相干的两个称呼，只有读到
        # 揭晓句才知道是同一人。这里把它当成**可撤销的候选**并入别名组，并在
        # 结果里留痕（identity_claims）；原文一个字都不改。
        identity_claims = find_identity_claims(all_text, raw_characters) if not self.explicit_mapping else []
        if identity_claims:
            alias_groups = _merge_identity_claims(alias_groups, identity_claims)
            characters = self.alias_resolver.merge_aliases(raw_characters, alias_groups)

        # 统一文本中的称呼（将别名替换为规范名）。
        # 只改**分析用的副本**：逐块留下「规范名文本 → 原文」的下标映射，
        # 这样下游的 span/quote 仍然从原文切，原称谓（阿禾）不会被改掉。
        alias_map = {}
        for group in alias_groups:
            canonical = group["canonical_name"]
            for alias in group["aliases"]:
                if alias != canonical:
                    alias_map[alias] = canonical

        offset_maps = [apply_aliases(chunk, alias_map) for chunk in converted_texts]
        converted_texts = [offset_map.text for offset_map in offset_maps]
        all_text = "\n".join(converted_texts)

        # ---- 原文坐标能不能用？三个前提 ----
        # 1. 有原文；2. 每段都知道自己在原文里的起点；3. 繁→简没有改字符
        #    （改了字符，段内局部下标就和原文对不上，这种时候宁可没有坐标）
        spans_usable = (
            source_raw is not None
            and source_spans is not None
            and len(source_spans) == len(converted_texts)
            and texts_unchanged
            and all(span is not None for span in source_spans)
        )
        if source_raw is not None and not spans_usable:
            coordinate_note = (
                "（未提供可用原文坐标：繁简转换改了字符或段落缺原文位置，"
                "span 留空而不猜测）"
            )

        def _build_remapper(index: int):
            """把第 index 段的局部坐标换回原文坐标；换不出来就返回 None。"""
            if not spans_usable:
                return None
            offset_map = offset_maps[index]
            base = source_spans[index][0]

            def remap(start: int, end: int) -> Optional[tuple[int, int]]:
                mapped = offset_map.to_source(start, end)
                if mapped is None:
                    return None
                return (base + mapped[0], base + mapped[1])

            return remap

        remappers = [_build_remapper(index) for index in range(len(converted_texts))]

        # 全文坐标下的别名替换记录：(原文起点, 原文终点, 原称谓, 规范名)。
        # 供「提及 → 实体」映射使用：正文不写，原称谓与它的位置都在这里。
        global_replacements: list[tuple[int, int, str, str]] = []
        if spans_usable:
            for index, offset_map in enumerate(offset_maps):
                base = source_spans[index][0]
                for source_start, source_end, raw_name, canonical in offset_map.replacements:
                    global_replacements.append(
                        (base + source_start, base + source_end, raw_name, canonical)
                    )
            global_replacements.sort()

        if verbose:
            print(f"  识别到 {len(characters)} 个独立人物（原始 {len(raw_characters)} 个实体）")
            if alias_map:
                print(f"  别名归一（只改分析副本，quote 仍取原文）：{alias_map}")

        # ---- Phase 1.5: 存储到 RAG 向量数据库 ----
        if verbose:
            print("[Phase 1.5/5] 构建 RAG 向量知识库...")
        try:
            from src.rag.knowledge_base import RAGKnowledgeBase
            rag_db = RAGKnowledgeBase()
            rag_db.add_texts(converted_texts, book or "未命名文本")
            if verbose:
                print("  RAG 向量知识库构建完成！")
        except Exception as e:
            if verbose:
                print(f"  RAG 向量库构建失败: {e}")

        # ---- Phase 2: 关系网络 ----
        if verbose:
            print("[Phase 2/5] 关系抽取与网络构建...")

        relations = []
        for i, chunk in enumerate(converted_texts):
            rels = self.relation_extractor.extract_relations_with_sentiment(
                chunk, characters
            )
            # 注入所属的块索引，用于后续时间轴演化分析
            for r in rels:
                r.chunk_index = i
                # 证据句的局部坐标换回原文坐标，quote 从原文切（原话不被别名改写）；
                # 换不回来（没有原文）时 span 归 None——局部下标不是原文坐标，不能冒充
                _remap_relation_evidence(
                    r, i, source_raw or "", remappers[i] if spans_usable else None,
                    replacements=global_replacements if spans_usable else None,
                    characters=characters,
                )
            relations.extend(rels)
            if verbose:
                print(f"  块 {i+1}/{len(converted_texts)} 提取完毕, 新增关系数: {len(rels)}")

        # ---- 情态门（关系）：条件/否定/转述/愿望里的"同框"不算真的互动过 ----
        relations_all = list(relations)
        if include_non_asserted:
            relations_excluded = []
            relations = relations_all
        else:
            relations_excluded = [
                r for r in relations_all if getattr(r, "modality", ASSERTED) != ASSERTED
            ]
            relations = filter_asserted(relations_all)

        # 把没有关系的角色也放进图里，否则可视化/统计里人数会和画像对不上
        G = self.network_builder.build_network(relations, extra_characters=characters)
        stats = self.network_builder.analyze_network()
        
        from src.models import NetworkAnalysis
        import networkx as nx
        
        network_analysis = NetworkAnalysis(
            degree_centrality=stats.degree_centrality,
            betweenness_centrality=stats.betweenness_centrality,
            communities=stats.communities,
            main_character=stats.main_character or "",
            density=stats.density,
            graph_data=nx.node_link_data(G),
            temporal_graphs=None
        )
        
        # 增加时间轴图谱切片计算 (Temporal Graph)
        temporal_graphs = []
        try:
            from collections import defaultdict
            import networkx as nx
            
            # 按 chunk_index 对关系进行分组
            chunk_relations = defaultdict(list)
            for r in relations:
                if hasattr(r, 'chunk_index') and r.chunk_index >= 0:
                    chunk_relations[r.chunk_index].append(r)
            
            # 如果存在时间轴信息，生成增量图谱
            if chunk_relations:
                sorted_indices = sorted(chunk_relations.keys())
                # 最多切 10 段只是前端渲染上限；按比例划分保证每块都被纳入，
                # 末段覆盖到最后一帧（旧写法用整除步长会丢尾部块却报 100%）
                stage_index_groups = stage_slices(sorted_indices)
                total_stages = len(stage_index_groups)

                accumulated_rels = []
                for stage, stage_indices in enumerate(stage_index_groups, 1):
                    for idx in stage_indices:
                        accumulated_rels.extend(chunk_relations[idx])

                    # 构建到当前阶段的增量图谱
                    stage_G = self.network_builder.build_network(accumulated_rels, set_as_current=False)
                    stage_data = nx.node_link_data(stage_G)
                    temporal_graphs.append({
                        "stage": stage,
                        "progress_percent": round((stage / total_stages) * 100),
                        "graph_data": stage_data
                    })
                
                network_analysis.temporal_graphs = temporal_graphs
        except Exception as e:
            if verbose:
                print(f"  生成时间轴图谱演化失败: {e}")

        if verbose:
            gated = (
                ""
                if include_non_asserted or not relations_excluded
                else f"（另有 {len(relations_excluded)} 条因情态不是 asserted 未入图）"
            )
            print(f"  提取 {len(relations)} 条关系，网络密度 {network_analysis.density:.3f}{gated}")

        # ---- Phase 3: 情节重构 ----
        if verbose:
            print("[Phase 3/5] 时间线与因果分析...")

        events = self.timeline_extractor.extract_events(
            converted_texts, characters, remappers
        )
        if spans_usable and source_raw is not None:
            # quote 一律从原文切：raw[span[0]:span[1]] == quote 是硬契约。
            # 原文只读：别名归一不改正文，规范名只出现在 characters / mentions 里。
            for event in events:
                if event.span is None:
                    continue
                event.quote = source_raw[event.span[0]:event.span[1]]
                event.raw_text = event.quote
                event.mentions = [
                    Mention(**mention) for mention in _collect_mentions(
                        event.quote, event.span, global_replacements, characters
                    )
                ]
        # 情态门（事件）：因果链 / 叙事弧 / 命运预测都是"基于已发生"的计算，
        # 条件句、否定句、转述句里的动作不能当事实。非 asserted 的事件仍全量
        # 留在 result.events 里（带 modality），不悄悄删。
        events_all = events
        events_asserted = filter_asserted(events_all)
        active_events = events_all if include_non_asserted else events_asserted

        causal_chains = self.causal_analyzer.analyze_causal_chains(active_events)

        narrative_arc = self.causal_analyzer.build_narrative_arc(active_events)

        if verbose:
            timed_events = [e for e in active_events if e.time]
            gated = (
                ""
                if include_non_asserted or len(events_asserted) == len(events_all)
                else f"，其中 {len(events_asserted)} 条为已发生（asserted）"
            )
            print(
                f"  提取 {len(events_all)} 个事件（{len(timed_events)} 个有时间信息）{gated}"
            )

        # ---- Phase 4: 人物刻画 ----
        if verbose:
            print("[Phase 4/5] 人物性格与关系动态...")

        profiles = self.profiler.profile_all(characters, converted_texts)

        if verbose:
            main_char = network_analysis.main_character or "?"
            print(f"  完成 {len(profiles)} 个人物刻画，主角: {main_char}")

        # ---- Phase 5: 叙事生成 ----
        if verbose:
            print("[Phase 5/5] 命运预测与故事生成...")

        destiny_results: Dict[str, DestinyPrediction] = {}
        for profile in profiles:
            destiny_results[profile.name] = self.destiny_predictor.predict_destiny(
                profile, narrative_arc
            )
            
        # 组装结果对象以传递给生成器
        result = NarrativeAnalysisResult(
            num_texts=len(texts),
            characters=characters,
            raw_characters=raw_characters,
            alias_groups=alias_groups,
            events=events_all,
            relations=relations,
            network_analysis=network_analysis,
            profiles=profiles,
            causal_chains=causal_chains,
            narrative_arc=narrative_arc,
            destiny_predictions=destiny_results,
            # 已分段输入：没有原文坐标就如实标出来，不编造
            input_mode="segmented",
            source_note="已分段输入：调用方直接给出了段落列表，没有原文坐标可回切",
            chunk_spans=[None] * len(texts),
            num_chapters=0,
            coordinate_note=coordinate_note,
            # 情态门：默认只认 asserted，被挡下的关系单独列出、事件全量保留
            include_non_asserted=include_non_asserted,
            modality_counts=count_modalities(events_all),
            asserted_event_count=len(events_asserted),
            relation_modality_counts=count_modalities(relations_all),
            relations_excluded=relations_excluded,
            analysis_notes=_analysis_notes(
                characters, events_all, relations,
                discovered=getattr(self.ner, "discovered_names", None),
            ),
        )

        # 这里 NarrativeGenerator 需要一个字典，为了兼容我们先将其 dump
        result_dict = result.model_dump()
        # 故事/摘要只讲"已发生"的事：条件句不能被叙述成事实
        result_dict["events"] = [event.model_dump() for event in active_events]
        story = self.narrative_generator.generate_story(result_dict, style="dramatic")
        summary = self.narrative_generator.generate_summary(result_dict)
        
        result.story = story
        result.summary = summary

        if verbose:
            print(f"  故事生成完毕，标题: {summary.get('title', '未知')}")
            print("分析完成！")

        return result

    def quick_analysis(self, texts: list[str]) -> dict[str, Any]:
        """快速分析（无输出），返回精简结果"""
        results = self.run(texts, verbose=False)

        return {
            "num_texts": results.num_texts,
            "num_characters": len(results.characters),
            "characters": results.characters,
            "main_character": results.network_analysis.main_character,
            # "事件数"按已发生算；全量（含条件/否定/转述）另给 num_events_all
            "num_events": results.asserted_event_count,
            "num_events_all": len(results.events),
            "modality_counts": results.modality_counts,
            "profiles": [
                {
                    "name": p.name,
                    "role": p.role_in_story,
                    "summary": p.personality_summary,
                }
                for p in results.profiles
            ],
            "network_density": results.network_analysis.density,
            "themes": results.summary.get("themes", []),
        }

    def visualize_network(
        self, output_path: str = "character_network.html", interactive: bool = True
    ) -> str:
        """生成网络可视化

        Args:
            output_path: 输出路径
            interactive: True 使用自包含 HTML，False 使用 matplotlib 静态图

        Returns:
            输出文件路径
        """
        self.visualizer.set_graph(self.network_builder.G)
        if interactive:
            return self.visualizer.to_standalone_html(output_path)
        else:
            return self.visualizer.to_matplotlib(output_path)


# ==========================================
# 带坐标的入口：parse_document → run_document
# ==========================================

@dataclass
class RunConfig:
    """一次运行的配置。

    入口（CLI / API / Streamlit / 实验脚本）自己注入依赖、实例化 pipeline，
    再把原来 ``run(texts, book=, verbose=)`` 的两个参数带进来。
    """

    pipeline: NarrativePipeline
    book: str = ""
    verbose: bool = True
    include_non_asserted: bool = False
    """是否让条件/否定/转述/愿望也参与"已发生"类计算。
    默认 False：因果链、叙事弧、命运预测、关系网络、时间轴图谱只吃 asserted。"""


def _check_document_coordinates(document: Document, texts: list[str]) -> None:
    """坐标契约自检：每个块的原文切片必须真的等于喂进流水线的文本。

    不等就说明有人改了 raw 或段落列表却没重新解析——这时宁可报错，
    也不能把对不上的坐标当成"原文位置"写进结果。
    """
    paragraphs = document.paragraphs
    if len(paragraphs) != len(texts):
        raise ValueError(
            f"文档段落数({len(paragraphs)})与待分析文本数({len(texts)})不一致，"
            "坐标无法一一对应"
        )
    for paragraph, text in zip(paragraphs, texts):
        sliced = document.raw[paragraph.start:paragraph.end]
        if sliced != text:
            raise ValueError(
                f"坐标契约被破坏：raw[{paragraph.start}:{paragraph.end}] = {sliced!r}，"
                f"但待分析文本是 {text!r}"
            )


def _mark_document_source(result: Any, document: Document) -> Any:
    """把「来源是带坐标文档」标到结果上（兼容 dict / 模型 / 未知假对象）。"""
    payload = {
        "input_mode": "document",
        "source_note": (
            f"带坐标文档输入：{len(document.chapters)} 章 / {len(document.paragraphs)} 段，"
            "坐标是 UTF-8 原文的 Unicode 码点下标（左闭右开）"
        ),
        "chunk_spans": [[p.start, p.end] for p in document.paragraphs],
        "num_chapters": len(document.chapters),
    }
    if isinstance(result, dict):
        result.update(payload)
        return result
    declared = getattr(type(result), "model_fields", None)
    for key, value in payload.items():
        # 不认识的结果对象（比如测试里的桩）就跳过，别硬塞不存在的字段
        if declared is not None and key not in declared:
            continue
        try:
            setattr(result, key, value)
        except (AttributeError, ValueError):
            continue
    return result


def _collect_mentions(
    quote: str,
    span: Optional[tuple[int, int]],
    replacements: list[tuple[int, int, str, str]],
    characters: list[str],
    chunk_index: int = -1,
) -> list[dict]:
    """句子里的「提及 → 实体」映射：原称谓 + 规范名 + 原文坐标。

    两类提及：
    1. 被别名归一改掉的（原文「阿禾」→ 规范名「林禾」）：``raw_name`` 是原称谓；
    2. 本来就叫规范名的（「许舟」）：``raw_name == canonical_name``。

    ``replacements`` 是**全文**坐标下的 ``(start, end, 原称谓, 规范名)``，
    只取落在 ``span`` 里的。没有原文坐标（span is None）时返回空列表——
    没有位置就没法谈"哪个位置的原称谓"。
    """
    if span is None or not quote:
        return []
    start, end = span
    mentions: list[dict] = []
    covered: set[tuple[int, int]] = set()
    for source_start, source_end, raw_name, canonical in replacements:
        if source_start >= start and source_end <= end:
            mentions.append({
                "raw_name": raw_name,
                "canonical_name": canonical,
                "span": (source_start, source_end),
                "quote": raw_name,
                "chunk_index": chunk_index,
            })
            covered.add((source_start, source_end))
    for name in characters:
        if not name:
            continue
        position = quote.find(name)
        while position >= 0:
            absolute = (start + position, start + position + len(name))
            if absolute not in covered:
                mentions.append({
                    "raw_name": name,
                    "canonical_name": name,
                    "span": absolute,
                    "quote": quote[position:position + len(name)],
                    "chunk_index": chunk_index,
                })
            position = quote.find(name, position + 1)
    mentions.sort(key=lambda item: item["span"])
    return mentions


def _merge_identity_claims(alias_groups, claims) -> list[dict]:
    """把「原来 A 就是 B」的结论并进别名组（B 当规范名）。

    - B 已在某组里当规范名 → 把 A 加进该组；
    - A 已在某组里当别名 → 该组的规范名保持不变，B 也并进来；
    - 都没有 → 新建一组 {canonical: B, aliases: [A]}。
    """
    groups = [dict(g, aliases=list(g.get("aliases") or [])) for g in alias_groups]
    for claim in claims:
        target = next((g for g in groups if g["canonical_name"] == claim.canonical), None)
        if target is None:
            # A 作为别名出现在别处时，沿用那一组的规范名，避免把已合并的组拆开
            owner = next((g for g in groups if claim.alias in g.get("aliases", [])), None)
            if owner is not None:
                if claim.canonical not in owner["aliases"]:
                    owner["aliases"].append(claim.canonical)
                continue
            target = {"canonical_name": claim.canonical, "aliases": [claim.alias]}
            groups.append(target)
            continue
        if claim.alias not in target["aliases"]:
            target["aliases"].append(claim.alias)
    return groups


def _analysis_notes(characters: list[str], events: list, relations: list,
                    discovered: Optional[list[str]] = None) -> list[str]:
    """这次结果能不能用——把「没算出来」和「本来就没有」分开说。

    真实长文实测（《兄弟》426K 字）暴露的问题：机器上没装 spaCy 中文模型、调用方
    又没给人物表时，后端起不来 NER 就降级成词典模式，而词典是空的 → characters
    为空 → 关系图、画像、命运预测全是空。结果对象本身看不出原因，读者会以为
    「这本书没有人物关系」。这里给一条人读的说明。

    现在补了「本地自动发现人名」：仍然要标注出来源，因为那是**候选**，不是权威词典。
    """
    notes: list[str] = []
    if discovered:
        notes.append(
            "人物是从正文自动发现的候选（没有提供人物表，也没有可用的 NER 后端）："
            + "、".join(discovered[:8])
            + ("…" if len(discovered) > 8 else "")
            + "。这些名字可能有误判或漏掉别称，核对后再用于结论；"
            "要精确请显式传人物表。"
        )
    if not characters:
        notes.append(
            "没有识别到人物：既没有传入人物表（character_names），也没有可用的 NER 后端"
            "（spaCy 中文模型或 transformers 模型），从正文自动发现也没找到候选"
            "（文本可能太短，或人名不合常见姓氏）。因此关系图、人物画像、命运预测都是空的——"
            "这不代表原文里没有人物。补词典（NarrativePipeline(character_names=[...])）"
            "或安装 spaCy 中文模型后重跑。"
        )
    elif not relations:
        notes.append(
            f"识别到 {len(characters)} 个人物但没抽出任何关系：可能是文本太短、"
            "或这些人名在文中从不共现。"
        )
    if not events:
        notes.append("没有抽到事件：检查文本是否被截断，或触发词表是否覆盖本书的动作词。")
    return notes


def _remap_relation_evidence(
    relation: Any,
    chunk_index: int,
    raw: str,
    remap,
    replacements: Optional[list[tuple[int, int, str, str]]] = None,
    characters: Optional[list[str]] = None,
) -> None:
    """把一条关系的证据句坐标换回原文，``quote`` 取原文切片，并补上提及映射。

    - 抽取器没给局部坐标（``span is None``，例如 LLM 分支或第三方抽取器）→
      保持 ``span=None``，``quote`` 保留它自己的句子，不猜测位置；
    - ``remap`` 返回 None（换算不了）→ 同样留空。
    """
    for item in getattr(relation, "evidence", None) or []:
        item.chunk_index = chunk_index
        if item.span is None or remap is None:
            item.span = None
            continue
        mapped = remap(item.span[0], item.span[1])
        if mapped is None:
            item.span = None
            continue
        item.span = mapped
        # quote 从原文切：原称谓（阿禾）不会被别名归一改掉
        item.quote = raw[mapped[0]:mapped[1]]
        if replacements is not None:
            item.mentions = [
                Mention(**mention) for mention in _collect_mentions(
                    item.quote, item.span, replacements, characters or [], chunk_index
                )
            ]


def run_document(document: Document, config: RunConfig) -> NarrativeAnalysisResult:
    """按带坐标的文档跑一遍流水线，并在结果里保留块级原文坐标。

    入口的统一接法：
        document = parse_document(raw)
        results = run_document(document, RunConfig(pipeline=pipeline, book=book))

    Args:
        document: ``parse_document`` 解析出来的文档
        config: 运行配置（pipeline / book / verbose）

    Returns:
        NarrativeAnalysisResult，``input_mode="document"``、``chunk_spans`` 是每段
        在原文中的 [start, end) 码点坐标。
    """
    texts = document.paragraph_texts()
    _check_document_coordinates(document, texts)
    run_kwargs: dict[str, Any] = {"book": config.book, "verbose": config.verbose}
    if config.include_non_asserted:
        # 只有显式打开才透传：默认值与 pipeline 的默认一致（只认 asserted），
        # 不必给每个入口的 run(...) 调用形状都多塞一个恒为 False 的参数。
        run_kwargs["include_non_asserted"] = True
    # 原文坐标用旁路递进去，保持 pipeline.run(texts, book=, verbose=) 的调用形状
    config.pipeline.set_coordinates(
        document.raw,
        [paragraph.span for paragraph in document.paragraphs],
    )
    try:
        result = config.pipeline.run(texts, **run_kwargs)
    finally:
        config.pipeline.clear_coordinates()
    return _mark_document_source(result, document)
