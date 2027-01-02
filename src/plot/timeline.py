"""时间线抽取器

从文本中提取时间信息并构建事件时间线。

两条判定原则
1. **事件由"动作/互动/状态变化"决定，不由"喂进来一段文本"决定。**
   一段文本可以产 0 个、1 个或多个事件：先按句切分，再逐句判定。
   时间词只负责给事件配时间，不决定成不成事件（"2024年1月15日。天色已晚。"
   有时间但没有动作，就不产事件）。
2. **时间换算不拿墙上时钟当故事内基准。**
   文内出现绝对时间就把它当锚点，后面的相对表达（昨天/下周…）相对锚点折算；
   没有锚点就保留相对表达本身（``TimeInfo.timestamp=None`` + 原文片段），
   不填一个"今天"进去。所以同一输入今天跑和明天跑结果一致。

第三条（2027-01 补）：**"有动作"不等于"发生了"**。
「许舟若肯救阿禾」有动作词，但它是条件句。所以每个事件额外带 ``modality``
（见 ``src/base/modality.py``）：asserted / conditional / negated / reported / wish。
事件照样产出来（不丢内容），由下游决定只拿 asserted 做"已发生"的计算。
"""

import re
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, List

from ..base.document import split_sentence_spans
from ..base.clause import split_clauses
from ..base.modality import CONDITIONAL, REPORTED, classify_modality
from ..models import Event, TimeInfo

# 把「本段文本内的局部坐标」换成「原文坐标」的函数；换不出来就给 None（不伪造）
SpanRemapper = Callable[[int, int], Optional[tuple[int, int]]]

# 触发词：动作 / 互动 / 状态变化（多字词，出现即视为"发生了事"）
ACTION_TRIGGERS = frozenset({
    "启动", "召开", "审查", "讨论", "参加", "汇报", "提出", "改进", "决定", "负责",
    "完成", "表扬", "批评", "责备", "配合", "理解", "认为", "表示", "发现", "看到",
    "听见", "感到", "答应", "拒绝", "同意", "反对", "命令", "请求", "要求", "邀请",
    # 求助类单独列出：「向…求助」是第一章要确认的那次互动，原报告的演示要求把它算成
    # 已发生事件；它与「救援」是两件事，不能合并（救援那条只数「救了 / 救起」）。
    "求助", "求救", "求援", "央求", "恳求", "哀求",
    "警告", "威胁", "承诺", "背叛", "帮助", "保护", "攻击", "击败", "打败", "打赢",
    "杀死", "杀掉", "干掉", "救下", "救出", "救了", "救命", "出手", "追赶", "逃走",
    "逃跑", "离开", "来到", "前往", "返回", "抵达", "启程", "拜见", "告别", "相遇",
    "争吵", "和好", "结婚", "嫁给", "娶了", "分离", "拿下", "交出", "拿起", "抓住",
    "抱住", "推开", "转身", "抬头", "低头", "点头", "摇头", "叹气", "沉默", "哭泣",
    "微笑", "冷笑", "皱眉", "咬牙", "出现", "消失", "去世", "死去", "醒来", "睡着",
    "成为", "变成", "变得", "死于", "死在", "走了", "来了", "去了", "跑了", "打了",
    "杀了", "说了", "问了", "笑了", "哭了", "喊了", "叫了",
})

# 单字动作词：只有在同一句里能对上已知参与者时才算"明确参与者行动"，
# 否则"他站着"这种描写会被误判成事件
SINGLE_CHAR_ACTIONS = frozenset(
    "说问答喊叫哭笑骂打杀救走跑坐躺睡醒死拿给抢夺推拉抱踢咬看听怕恨爱追逃藏找"
    "送收买卖吃喝穿戴抬举扔丢砍斩刺射跳爬摔撞骗逼拦挡扶帮护守攻退出回起落开关"
    "断碎烧偷跪拜嫁娶病疼累饿"
    # 「去/见/遇」是最常见的位移与相见动作，漏了它们「老刘要去县城」这种句子连事件
    # 都不算（难例集「相对时间有锚点」两条就是这么丢的）。
    # **不收「来」**：「原来/本来/后来」里都有它，会把身份揭晓句误判成事件（实测）。
    "去见遇"
)

# 预编译：句子逐个去 `in` 比对上百个词太慢，长文本会明显拖慢
_MULTI_TRIGGER_RE = re.compile(
    "|".join(sorted((re.escape(word) for word in ACTION_TRIGGERS), key=len, reverse=True))
)
_SINGLE_TRIGGER_RE = re.compile("[" + re.escape("".join(sorted(SINGLE_CHAR_ACTIONS))) + "]")



# ---- 相对时间的结构化解析：三天后 / 半个月前 / 第 2 天 ----------------------
_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_UNIT_DAYS = {"天": 1, "日": 1, "周": 7, "星期": 7, "个月": 30, "月": 30, "年": 365}
_AFTER_BEFORE = re.compile(
    r"(?P<num>\d+|[一二两三四五六七八九十]+)\s*(?P<unit>个月|星期|天|日|周|月|年)\s*"
    r"(?P<dir>以后|之后|后|以前|之前|前)")


def _cn_number(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if token.startswith("十"):
        return 10 + _CN_NUM.get(token[1:], 0)
    if token.endswith("十"):
        return _CN_NUM.get(token[0], 0) * 10
    if len(token) == 2 and token[0] == "十":
        return 10 + _CN_NUM.get(token[1], 0)
    if len(token) == 1:
        return _CN_NUM.get(token)
    if len(token) == 2 and all(ch in _CN_NUM for ch in token):
        return _CN_NUM[token[0]] * 10 + _CN_NUM[token[1]]
    return None


def _relative_days(text: str) -> Optional[tuple[int, str]]:
    """把「三天后 / 半个月前 / 第 2 天」算成 (天数偏移, 原表达)。"""
    match = _AFTER_BEFORE.search(text)
    if match:
        amount = _cn_number(match.group("num"))
        if amount is not None:
            days = amount * _UNIT_DAYS[match.group("unit")]
            if match.group("dir") in ("以前", "之前", "前"):
                days = -days
            return (days, match.group(0))
    ordinal = re.search(r"第(?P<num>\d+|[一二两三四五六七八九十]+)(?P<unit>天|日)", text)
    if ordinal:
        amount = _cn_number(ordinal.group("num"))
        if amount is not None:
            return (amount - 1, ordinal.group(0))
    half = re.search(r"半个月(以后|之后|后|以前|之前|前)", text)
    if half:
        days = 15 if half.group(1) not in ("以前", "之前", "前") else -15
        return (days, half.group(0))
    return None

class TimelineExtractor:
    """时间线抽取器

    从文本中识别绝对时间和相对时间，提取事件并按时间排序。
    """

    def __init__(self, base_time: Optional[datetime] = None):
        """
        Args:
            base_time: 相对时间的**外部锚点**（可选）。
                不传就表示"没有故事内基准"：相对时间保留表达、不折算成具体日期。
                这里刻意不再用 ``datetime.now()``——那会让同一份文本隔天跑出不同结果。
        """
        self.base_time = base_time

        # 时间表达式模式
        self.time_patterns: dict[str, Any] = {
            "absolute": [
                r"(\d{4})年(\d{1,2})月(\d{1,2})日",
                r"(\d{4})-(\d{1,2})-(\d{1,2})",
                r"(\d{4})/(\d{1,2})/(\d{1,2})",
                r"(\d{1,2})月(\d{1,2})日",
                r"(\d{4})年",
            ],
            "relative": {
                "昨天": -1,
                "昨天下午": -1,
                "昨天上午": -1,
                "昨晚": -1,
                "今天": 0,
                "今天上午": 0,
                "今天下午": 0,
                "今晚": 0,
                "明天": 1,
                "后天": 2,
                "前天": -2,
                "上周": -7,
                "本周": 0,
                "下周": 7,
                "上个月": -30,
                "下个月": 30,
                "上周五": -3,
                "上上周": -14,
            },
        }

    def set_base_time(self, base_time: Optional[datetime]):
        """设置相对时间的外部锚点（None = 不折算，保留相对表达）"""
        self.base_time = base_time

    # ------------------------------------------------------------------
    # 事件抽取
    # ------------------------------------------------------------------
    def extract_events(
        self,
        texts: list[str],
        characters: Optional[list[str]] = None,
        remappers: Optional[list[Optional[SpanRemapper]]] = None,
    ) -> List[Event]:
        """从文本列表中提取事件

        每段先按句切分，再逐句判定：句子里有动作/互动/状态变化触发词，
        或者已知参与者做了动作，才产事件；否则这一句不产事件。
        一段因此可以产 0 个或多个事件。

        Args:
            texts: 文本列表（通常一段一项）
            characters: 已知人物列表（可选；参与判定"明确参与者行动"与事件参与者）
            remappers: 可选，与 ``texts`` 等长。``remappers[i](start, end)`` 把第 i 段
                里的局部坐标换成**原文**坐标；给出时事件会带 ``span``
                （没给出、或 remapper 返回 None 时 ``span is None``，不伪造坐标）。
                ``quote`` 由调用方从原文切——那段文本在原文里的位置只有调用方知道。

        Returns:
            按时间排序的 Event 列表
        """
        events: List[Event] = []
        # 文内绝对时间的滚动锚点：从外部锚点起步，读到绝对时间就更新
        anchor = self.base_time

        for text_index, text in enumerate(texts):
            if not text or not text.strip():
                continue
            remap = remappers[text_index] if remappers else None

            # 时间词只提供时间：先在这一段找绝对时间，找到就更新锚点
            absolute = self._extract_absolute_time(text, anchor)
            if absolute is not None and absolute.timestamp is not None:
                anchor = absolute.timestamp

            paragraph_time = absolute or self._extract_relative_time(text, anchor)

            for local_start, local_end in split_sentence_spans(text):
                sentence = text[local_start:local_end]
                time_info = self._extract_time(sentence, anchor) or paragraph_time
                # 抽取单位从「整句」下到「小句」：一句话里可能有多个动作
                # （`张三骂了李四，又打了李四。`），也可能只有后半句在「说」的
                # 内容里（`张三说李四偷了钱。` → 后半句是转述）。
                clauses = split_clauses(sentence)
                # 只含时间词、没有动作的小句（「昨天，」）并到后一小句里：
                # 这样事件的原文片段仍带着时间词，证据不会丢上下文。
                merged: list = []
                carry = None
                for clause in clauses:
                    if carry is not None:
                        clause = type(clause)(
                            span=(carry.span[0], clause.span[1]),
                            text=carry.text + clause.text,
                            quoted=clause.quoted,
                            conditional=clause.conditional,
                        )
                        carry = None
                    if (not self._has_trigger(clause.text, characters)
                            and self._extract_time(clause.text, anchor) is not None
                            and clause is not clauses[-1]):
                        carry = clause
                        continue
                    merged.append(clause)
                if carry is not None:
                    merged.append(carry)

                for clause in merged:
                    clause_text = clause.text
                    if not self._has_trigger(clause_text, characters):
                        continue
                    if clause.conditional:
                        # 条件辖域延伸到句末：`如果…，…就能…` 的后半句也不是已发生
                        modality = CONDITIONAL
                    elif clause.quoted:
                        # 引语内容："他说X" 只说明他说了，不说明 X 发生过
                        modality = REPORTED
                    else:
                        modality = classify_modality(clause_text)
                    c_start = local_start + clause.span[0]
                    c_end = local_start + clause.span[1]
                    span = remap(c_start, c_end) if remap is not None else None
                    events.append(Event(
                        time=time_info,
                        characters=[c for c in characters if c in clause_text] if characters else [],
                        description=self._extract_event_description(clause_text),
                        raw_text=clause_text.strip(),
                        # 「有动作」≠「发生了」：条件/否定/转述/愿望单标出来，
                        # 下游默认只认 asserted（见 base/modality.py）
                        modality=modality,
                        span=span,
                        # 有原文坐标时 quote 由调用方用原文切（保证 quote 是原话）；
                        # 没有坐标就退回这句小句本身（已分段输入的旧语义）
                        quote="" if span is not None else clause_text.strip(),
                    ))

        # 按时间排序：有时间的排前面，无时间的排后面
        def sort_key(e: Event):
            t = e.time
            if t and t.timestamp:
                return (0, t.timestamp)
            return (1, datetime.max)

        events.sort(key=sort_key)
        return events

    def _has_trigger(self, sentence: str, characters: Optional[list[str]] = None) -> bool:
        """这句里有没有"事情发生"

        两档：
        1. 动作/互动/状态变化触发词（多字词表）直接命中；
        2. 已知参与者出现在句子里，且句子里有单字动作词 —— 也就是"明确参与者行动"。
           这一档必须同时有参与者，否则"他站着"这类描写会全变成事件。
        """
        if _MULTI_TRIGGER_RE.search(sentence):
            return True
        if not characters:
            return False
        has_participant = any(name in sentence for name in characters)
        return has_participant and _SINGLE_TRIGGER_RE.search(sentence) is not None

    # ------------------------------------------------------------------
    # 时间解析
    # ------------------------------------------------------------------
    def _extract_time(self, text: str, anchor: Optional[datetime] = None) -> Optional[TimeInfo]:
        """从单段文本中提取时间信息（绝对优先，其次相对）"""
        return self._extract_absolute_time(text, anchor) or self._extract_relative_time(text, anchor)

    def _extract_absolute_time(
        self, text: str, anchor: Optional[datetime] = None
    ) -> Optional[TimeInfo]:
        """绝对时间。只有"月日"没有"年"时用锚点的年份补；连锚点都没有就保留原表述。"""
        for pattern in self.time_patterns["absolute"]:
            match = re.search(pattern, text)
            if not match:
                continue
            groups = match.groups()
            try:
                year: Optional[int]
                month: Optional[int] = None
                day: Optional[int] = None
                if len(groups) == 3:
                    year, month, day = map(int, groups)
                elif len(groups) == 2:
                    month, day = map(int, groups)
                    year = anchor.year if anchor is not None else None
                else:
                    year, month, day = int(groups[0]), 1, 1

                if year is None:
                    # 没有年份也没有锚点：别拿墙上时钟的年份硬填
                    return TimeInfo(type="absolute", text=match.group(), timestamp=None)
                if month and day:
                    return TimeInfo(
                        type="absolute",
                        timestamp=datetime(year, month, day),
                        text=match.group(),
                    )
            except ValueError:
                continue
        return None

    def _extract_relative_time(
        self, text: str, anchor: Optional[datetime] = None
    ) -> Optional[TimeInfo]:
        """相对时间。有锚点就折算，没有锚点就只保留表达（timestamp=None）。"""
        # 先认「数字 + 时间单位 + 前后」这种能算的结构：三天后 / 半个月前 / 第 2 天
        computed = _relative_days(text)
        if computed is not None:
            days, reference = computed
            timestamp = anchor + timedelta(days=days) if anchor is not None else None
            return TimeInfo(type="relative", reference=reference, timestamp=timestamp, text=reference)
        # 长词优先："上周五"不能被"上周"抢先命中
        for relative_word in sorted(self.time_patterns["relative"], key=len, reverse=True):
            if relative_word in text:
                timestamp = None
                if anchor is not None:
                    timestamp = anchor + timedelta(days=self.time_patterns["relative"][relative_word])
                return TimeInfo(
                    type="relative",
                    reference=relative_word,
                    timestamp=timestamp,
                    text=relative_word,
                )
        return None

    def _extract_event_description(self, text: str) -> str:
        """从文本中提取事件描述

        尝试使用 jieba 分词提取关键动词短语，失败则返回文本前段。
        """
        try:
            import jieba
            words = list(jieba.cut(text))
            # 找动词附近的短语
            for i, w in enumerate(words):
                if len(w) >= 2:
                    # 取动词前后各一个词
                    start = max(0, i - 1)
                    end = min(len(words), i + 3)
                    phrase = "".join(words[start:end])
                    if len(phrase) >= 4:
                        return phrase
        except ImportError:
            pass

        # 回退：返回前 80 个字符作为摘要
        return text[:80].replace("\n", " ") + ("..." if len(text) > 80 else "")

    def get_timeline_summary(self, events: List[Event]) -> list[str]:
        """生成可读的时间线摘要

        Args:
            events: extract_events 的输出

        Returns:
            格式化的时间线条目列表
        """
        lines = []
        for i, event in enumerate(events, 1):
            time_info = event.time
            if time_info and time_info.timestamp:
                ts = time_info.timestamp
                time_str = ts.strftime("%Y年%m月%d日")
            elif time_info and time_info.reference:
                # 没有锚点折算不出来，就把相对表达原样显示
                time_str = f"相对时间（{time_info.reference}，无文内锚点）"
            else:
                time_str = "未知时间"

            chars = "、".join(event.characters) or "未知人物"
            desc = event.description

            lines.append(f"[{i}] {time_str} | {chars} | {desc}")

        return lines
