"""数字人文叙事分析领域模型定义

使用 Pydantic 定义核心数据结构，提供强类型校验和自动序列化。
"""

from typing import List, Dict, Optional, Any, Literal, Tuple
from datetime import datetime
from pydantic import BaseModel, Field

# ==========================================
# 1. 基础模型 (Base Models)
# ==========================================

class TimeInfo(BaseModel):
    """时间信息"""
    type: str = Field(..., description="时间类型：absolute 绝对时间，relative 相对时间")
    text: str = Field(..., description="原始文本表述")
    timestamp: Optional[datetime] = Field(None, description="解析后的时间戳")
    reference: Optional[str] = Field(None, description="相对时间的参照词（如：昨天）")


class Mention(BaseModel):
    """一次「提及」：原文里的某个称呼 → 归并到的规范名。

    别名归一（阿禾 → 林禾）以前是**改写正文**，后续步骤只能看到改过的文本，
    与「原文只读、提及位置关联人物 ID」相反。现在正文不改，改的是这张映射：
    哪一段原文、哪个原称谓、归到哪个规范名。同一个事件里既有原称谓也有规范名。
    """
    raw_name: str = Field(..., description="原文里的原称谓，例如「阿禾」")
    canonical_name: str = Field(..., description="归并后的规范名，例如「林禾」；"
                                                 "本来就叫规范名时与 raw_name 相同")
    span: Optional[Tuple[int, int]] = Field(
        default=None, description="该提及在原文中的 [start, end) 码点坐标"
    )
    quote: str = Field(default="", description="原文切片，等于 raw_name")
    chunk_index: int = Field(default=-1, description="所在文本块的索引")

    @property
    def is_alias(self) -> bool:
        """这条提及是不是被别名归一并掉的（原称谓 ≠ 规范名）。"""
        return self.raw_name != self.canonical_name


class Event(BaseModel):
    """叙事事件

    ``modality`` 是**情态标注**：这句说的是「已经发生」，还是条件/否定/转述/愿望。
    取值（判定规则见 ``src/base/modality.py``，词面规则、不调模型）：

    ==============  ==========================================  ==========================
    取值            含义                                        典型说法
    ==============  ==========================================  ==========================
    ``asserted``    已发生（**下游默认只认它**）                「许舟救了林禾。」
    ``conditional`` 条件、假设                                  「许舟若肯救阿禾，…」
    ``negated``     否定、未发生                                「林禾没有答应许舟的请求。」
    ``reported``    转述、传闻（说/听说/据说…）                 「据说许舟救了林禾。」
    ``wish``        愿望、未发生                                「但愿许舟能救阿禾。」
    ==============  ==========================================  ==========================

    为什么要有这个字段：事件判据只看「有没有动作词」，假设句里的动作同样会命中
    触发词。关系网络/因果链/命运预测都是「基于已发生」的计算，把假设句算成事实
    就是凭空造情节。所以这里标出来，下游默认只取 ``asserted``；非 asserted 的
    事件**不删除**，仍在 ``NarrativeAnalysisResult.events`` 里可查。
    """

    description: str = Field(..., description="事件摘要描述")
    raw_text: str = Field(..., description="原始文本段落")
    characters: List[str] = Field(default_factory=list, description="参与该事件的人物列表")
    time: Optional[TimeInfo] = Field(None, description="事件发生的时间")
    modality: Literal[
        "asserted", "conditional", "negated", "reported", "wish"
    ] = Field(
        default="asserted",
        description="情态：asserted 已发生 / conditional 条件 / negated 否定 / "
                    "reported 转述 / wish 愿望；下游「已发生」类计算默认只认 asserted",
    )

    # ---- 证据坐标：能回指原句（见 base/document.py 的坐标契约） ----
    span: Optional[Tuple[int, int]] = Field(
        default=None,
        description="事件所在句在**原文**里的 [start, end) 码点坐标（左闭右开）；"
                    "已分段输入（run(list[str])）没有原文可回切时为 None，不伪造坐标",
    )
    quote: str = Field(
        default="",
        description="原文切片，必须满足 raw[span[0]:span[1]] == quote；"
                    "没有坐标时退回本事件的句子文本（已分段输入的旧语义）。"
                    "**原文只读**：别名归一（阿禾→林禾）不会改这里，"
                    "改的是 characters / mentions",
    )
    mentions: List[Mention] = Field(
        default_factory=list,
        description="句子里每个提及的原称谓 → 规范名（含原文坐标）；"
                    "原称谓不再被改写，规范名放在这里",
    )


class Evidence(BaseModel):
    """一条证据：指向原文的坐标 + 原话切片。

    契约（硬）：``quote == raw[span[0]:span[1]]``。``span`` 是**原文**的 Unicode
    码点下标、左闭右开；已分段输入（没有原文）时 ``span is None`` 且 ``quote``
    就是当时喂进抽取器的那句文本（旧语义，不伪造坐标）。
    """
    span: Optional[Tuple[int, int]] = Field(
        default=None, description="原文中的 [start, end) 码点坐标；无原文时为 None"
    )
    quote: str = Field("", description="原文切片，raw[span] 必须等于它")
    modality: Literal[
        "asserted", "conditional", "negated", "reported", "wish"
    ] = Field(default="asserted", description="这句证据的情态")
    chunk_index: int = Field(default=-1, description="证据句所属文本块的索引")
    mentions: List[Mention] = Field(
        default_factory=list,
        description="这句证据里的提及 → 实体映射（原称谓 + 规范名 + 坐标）",
    )


class Relation(BaseModel):
    """人物关系互动

    ``modality`` 取的是**支撑这条关系的证据句**的情态（见 ``src/base/modality.py``）：
    条件/否定/转述句里出现的同框，不等于「两人真的互动过」，所以默认不进网络图；
    被排除的那部分在 ``NarrativeAnalysisResult.relations_excluded`` 里可查。
    同一条边有多句证据时，只要有任意一句是 asserted 就算 asserted。
    """
    source: str = Field(..., description="发起方/主体")
    target: str = Field(..., description="接收方/客体")
    type: str = Field(default="unknown", description="关系类型，例如：朋友、死敌、师徒等")
    context_snippet: str = Field(default="", description="原著中能体现这段关系的简短原文片段")
    context: str = Field(default="", description="提取该关系的上下文文本")
    chunk_index: int = Field(default=-1, description="所属文本块的顺序索引，用于时间轴演化分析")
    position: int = Field(default=0, description="在文本中的位置索引")
    sentiment: Literal['positive', 'negative', 'neutral'] = Field(default='neutral', description="情感极性：敌对/亲密/中立")
    time: Optional[TimeInfo] = Field(None, description="互动发生的时间")
    location: str = Field(default="", description="关系发生的地点/场景")
    modality: Literal[
        "asserted", "conditional", "negated", "reported", "wish"
    ] = Field(
        default="asserted",
        description="证据句的情态；asserted（已发生）才默认进网络图/时间轴，"
                    "其余在 relations_excluded 里可查",
    )
    evidence: List[Evidence] = Field(
        default_factory=list,
        description="这条关系在原文里的证据句，**一对人物多次互动就保留多条**；"
                    "每条带 [start, end) 码点坐标与原话切片，"
                    "从图里的一条边能顺着它查到原句",
    )

# ==========================================
# 2. 人物画像模型 (Character Profiles)
# ==========================================

class Traits(BaseModel):
    """大五人格及扩展特质 (归一化到 0-1)"""
    leadership: float = 0.0
    creativity: float = 0.0
    agreeableness: float = 0.0
    conscientiousness: float = 0.0
    extraversion: float = 0.0
    emotional_stability: float = 0.0
    assertiveness: float = 0.0
    cooperativeness: float = 0.0

class EmotionProfile(BaseModel):
    """人物情感特征"""
    dominant: str = Field(default="neutral", description="主导情感")
    valence: str = Field(default="neutral", description="情感效价 (positive, negative, neutral)")
    distribution: Dict[str, int] = Field(default_factory=dict, description="各种情感词的出现频次")

class CommunicationStyle(BaseModel):
    """沟通风格"""
    verbosity: float = 0.0
    frequency: int = 0
    initiation: int = 0
    responsiveness: int = 0

class CharacterProfile(BaseModel):
    """人物完整画像"""
    name: str = Field(..., description="人物规范名称")
    role_in_story: str = Field(default="background", description="在故事中的角色地位 (protagonist, supporting, minor, background)")
    personality_summary: str = Field(default="", description="性格自然语言总结")
    total_mentions: int = Field(default=0, description="被提及的总次数")
    presence_ratio: float = Field(default=0.0, description="出场率")
    traits: Traits = Field(default_factory=Traits)
    emotions: EmotionProfile = Field(default_factory=EmotionProfile)
    communication_style: CommunicationStyle = Field(default_factory=CommunicationStyle)
    locations: List[str] = Field(default_factory=list, description="该人物常出现的地点")

# ==========================================
# 3. 网络分析模型 (Network Analysis)
# ==========================================

class NetworkStats(BaseModel):
    """社交网络统计指标"""
    num_characters: int = 0
    num_relations: int = 0
    density: float = 0.0
    main_character: Optional[str] = None
    bridge_character: Optional[str] = None
    communities: List[List[str]] = Field(default_factory=list, description="社区划分列表")
    degree_centrality: Dict[str, float] = Field(default_factory=dict)
    betweenness_centrality: Dict[str, float] = Field(default_factory=dict)

# ==========================================
# 4. 情节与命运模型 (Plot & Destiny)
# ==========================================

class CausalChain(BaseModel):
    """因果链节点"""
    event: Event
    index: int
    causes: List[Event] = Field(default_factory=list)
    effects: List[Event] = Field(default_factory=list)
    is_turning_point: bool = False

class NarrativeArc(BaseModel):
    """叙事弧线 (五幕剧结构)"""
    exposition: List[Event] = Field(default_factory=list)
    rising_action: List[Event] = Field(default_factory=list)
    climax: List[Event] = Field(default_factory=list)
    falling_action: List[Event] = Field(default_factory=list)
    resolution: List[Event] = Field(default_factory=list)

class DestinyPrediction(BaseModel):
    """单个人物命运预测结果"""
    character: str
    overall_outlook: Literal['positive', 'negative', 'neutral'] = Field(..., description="总体走向 (positive, negative, neutral)")
    overall_confidence: float = Field(..., description="预测置信度")
    summary: str = Field(..., description="命运预测总结")
    predictions: List[Dict[str, Any]] = Field(default_factory=list, description="具体的预测细项")

# ==========================================
# 5. 全局流水线结果 (Pipeline Result)
# ==========================================

class NetworkAnalysis(BaseModel):
    degree_centrality: Dict[str, float]
    betweenness_centrality: Dict[str, float]
    communities: List[List[str]]
    main_character: str
    density: float = 0.0
    graph_data: Dict
    temporal_graphs: Optional[List[Dict]] = Field(default=None, description="按时间/章节序列演化的图谱快照")

class NarrativeAnalysisResult(BaseModel):
    """端到端流水线输出总模型"""
    num_texts: int
    characters: List[str]
    raw_characters: List[str]
    alias_groups: List[Dict[str, Any]]
    
    events: List[Event]
    relations: List[Relation]
    
    network_analysis: NetworkAnalysis
    profiles: List[CharacterProfile]
    
    causal_chains: List[CausalChain]
    narrative_arc: NarrativeArc
    destiny_predictions: Dict[str, DestinyPrediction]
    
    story: str = ""
    summary: Dict[str, Any] = Field(default_factory=dict)

    # ---- 情态门：默认只让 asserted（已发生）进「已发生」类计算 ----
    include_non_asserted: bool = Field(
        default=False,
        description="是否把 conditional/negated/reported/wish 也当成已发生参与计算。"
                    "默认 False（关）：因果链、叙事弧、命运预测、关系网络、"
                    "时间轴图谱只吃 asserted",
    )
    modality_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="事件的情态分布 {asserted: n, conditional: m, ...}；"
                    "events 里保留了全部事件，非 asserted 的按 modality 字段筛",
    )
    asserted_event_count: int = Field(
        default=0, description="asserted（已发生）事件条数，events 的一个子集"
    )
    relation_modality_counts: Dict[str, int] = Field(
        default_factory=dict, description="关系的证据句情态分布"
    )
    relations_excluded: List[Relation] = Field(
        default_factory=list,
        description="因情态不是 asserted 而未参与网络/时间轴计算的关系；"
                    "默认不悄悄丢，放在这里可查",
    )

    # ---- 输入来源：坐标能不能回切原文，由这两个字段说清楚 ----
    input_mode: str = Field(
        default="segmented",
        description="输入来源：document=parse_document 的带坐标原文；"
                    "segmented=调用方直接给了段落列表（旧 run(texts) 路径，没有原文坐标）",
    )
    source_note: str = Field(default="", description="来源说明（人读的一段话）")
    chunk_spans: List[Optional[List[int]]] = Field(
        default_factory=list,
        description="每个文本块在原文中的 [start, end) 码点坐标；"
                    "已分段输入时是 [None] * num_texts，不伪造坐标",
    )
    num_chapters: int = Field(default=0, description="文档章节数；已分段输入时为 0")
    coordinate_note: str = Field(
        default="",
        description="坐标可用性说明：这次为什么没给 span（繁简转换改了字符 / "
                    "段落缺原文位置 / 已分段输入）；空串表示坐标可用",
    )
    analysis_notes: List[str] = Field(
        default_factory=list,
        description="这次分析的可用性提示（人读）。例如「没识别到人物 → 关系图为空」，"
                    "用来区分「这本书真没有人物关系」和「缺词典/NER 后端所以没算出来」",
    )
