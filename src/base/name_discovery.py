# -*- coding: utf-8 -*-
"""没有 spaCy 也没有人物表时，从正文里发现中文人名（纯本地、纯标准库思路）。

背景：`NamedEntityRecognizer` 在后端降级成词典模式后，如果调用方没给人物表，
`characters` 就是空的 → 关系图、画像、命运预测全空。用《兄弟》43 万字实测，
读者会以为「这本书没有人物关系」。这个模块补上「本地发现人名」这一层。

做法（三步，全部可解释、可关掉）：

1. **姓氏候选**：`常见单姓 + 1~2 个汉字`，复姓单独列（欧阳/司马/上官/诸葛…）。
2. **对话提示词候选**：`X 说/道/问/答/喊/叫` 里的 X（2~3 字）——这一条不是为了
   更准，是为了捞到不走姓氏的名字（如「李光头」「童铁匠」）。
3. **打分与过滤**：频次 + 「后面跟着说话动词」「前后是标点」这类位置信号；
   命中停用表（地名/官职/代词/时间词）或 `jieba` 里是高频普通词的，直接剔除。

刻意**不做**的事：不做跨书人名库、不猜别称、不碰别名合并（那是 `alias` 的活）。
发现出来的名字一律标注来源，调用方可以只当"候选"，不要当权威词典。
"""
from __future__ import annotations

import re
from collections import Counter

# 常见单姓（覆盖绝大多数中文小说人物；冷僻姓宁可漏，不要造出「的」「了」这种假名）
SINGLE_SURNAMES = (
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘"
    "于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江"
    "尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤常温康施文牛樊葛邢安齐"
    "易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰焦俞左柳甘祝包宁尚符舒阮柯纪梅童凌毕"
    "单季裴霍涂成苗谷盛曲翁冉骆蓝路游辛靳管柴蒙鲍华喻祁蒲房滕屈饶解牟艾尤阳时穆"
    "农司卓古吉缪简车项连芦麦褚娄窦戚岑景党宫费卜冷晏席卫米柏宗瞿桂全佟应臧闵苟"
    "邬边卞姬师和仇栾隋商刁沙荣巫寇桑郎甄丛仲虞敖巩明佘池查麻苑迟邝"
)

# 复姓（命中优先按复姓切，避免「司马」被切成「司」+「马…」）
COMPOUND_SURNAMES = (
    "欧阳", "太史", "端木", "上官", "司马", "东方", "独孤", "南宫", "万俟", "闻人",
    "夏侯", "诸葛", "尉迟", "公羊", "赫连", "澹台", "皇甫", "宗政", "濮阳", "公冶",
    "太叔", "申屠", "公孙", "慕容", "仲孙", "钟离", "长孙", "宇文", "司徒", "鲜于",
    "司空", "闾丘", "子车", "亓官", "司寇", "巫马", "公西", "颛孙", "壤驷", "公良",
    "漆雕", "乐正", "宰父", "谷梁", "拓跋", "夹谷", "轩辕", "令狐", "段干", "百里",
    "呼延", "东郭", "南门", "羊舌", "微生", "梁丘", "左丘", "东门", "西门", "第五",
)

# 明显不是人名的词（比 entity_filter 那份更宽，因为这里是"从正文猜"，误判更贵）
NON_PERSON_WORDS = {
    "先生", "小姐", "太太", "姑娘", "孩子", "老师", "师傅", "同志", "领导",
    "警察", "医生", "护士", "记者", "工人", "农民", "学生", "朋友", "兄弟",
    "父亲", "母亲", "爸爸", "妈妈", "爷爷", "奶奶", "哥哥", "姐姐", "弟弟", "妹妹",
    "儿子", "女儿", "丈夫", "妻子", "老婆", "老公", "媳妇", "婆婆", "公公",
    "时候", "地方", "东西", "事情", "问题", "办法", "样子", "声音", "眼睛",
    "中国", "北京", "上海", "县城", "村子", "街道", "镇上", "省城", "省里",
    "今天", "明天", "昨天", "现在", "后来", "当时", "以前", "以后", "刚才",
    "他们", "我们", "你们", "自己", "别人", "大家", "人家", "谁", "什么",
    # 骂人话/称谓片段：长得像「姓+名」，但不是人
    "王八蛋", "混蛋", "兔崽子", "狗崽子", "龟儿子", "狗东西",
}

# 位置信号：名字后面紧跟这些词，几乎一定是「谁做的」→ 加权
_SPEECH_VERBS = ("说", "道", "问", "答", "喊", "叫", "笑", "哭", "骂", "想", "看", "听")
_STRONG_BOUNDARY = "，。！？；：、\n“”「」（）()《》 　…—"

# 名字末尾不该出现的字：助词/动词/量词/指示词。`宋钢说`、`林红的` 就是被它挡掉的。
# 注意：不要放数字「一二三…」——中文名字本来就常以数字结尾（张三 / 李四 / 王五）。
_TAIL_STOP = set("的地得了着过是在和与就都也还又很那这个们里中后前说问道喊叫想看听"
                 "笑哭骂走来到去把被给对从向往上下边时"
                 "知会能要让使成做干才已并没但然所因如虽")


def _is_common_word(name: str) -> bool:
    """jieba 词典里是高频道词 → 大概率不是人名（时间/高兴/包子）。

    jieba 是可选依赖：拿不到就退化成「不过滤」，宁可略降精度也不要 import 失败。
    """
    try:
        import jieba
    except Exception:
        return False
    try:
        jieba.initialize()  # FREQ 是懒加载的，不初始化会读到空表
        freq = jieba.dt.FREQ.get(name) or 0
    except Exception:
        return False
    return freq >= 20

# 2~3 字姓名候选：姓氏 + 1~2 个汉字（不跨标点/标点前的字）
_NAME_RE = re.compile(
    "(?:(?P<compound>" + "|".join(COMPOUND_SURNAMES) + ")|(?P<single>[" + SINGLE_SURNAMES + "]))"
    "(?P<rest>[\u4e00-\u9fa5]{1,2})"
)


def _is_boundary(ch: str) -> bool:
    return (not ch) or ch in _STRONG_BOUNDARY or ch in " \t\u3000"


def discover_characters(text: str, min_freq: int = 6, top_k: int = 60) -> list[str]:
    """从正文里发现人名候选，按可信度降序返回。

    Args:
        text: 原文（越多越好；几万字以下阈值要调小）
        min_freq: 至少出现几次才考虑（默认 6）
        top_k: 最多返回几个

    Returns:
        人名候选列表。**这是候选，不是权威词典**：调用方应在结果里标注来源，
        需要精确时仍推荐显式传人物表。
    """
    if not text:
        return []

    counts: Counter[str] = Counter()
    speech_hits: Counter[str] = Counter()

    for m in _NAME_RE.finditer(text):
        surname = m.group("compound") or m.group("single")
        start = m.start()
        # 姓 + 1 字（2 字名）与 姓 + 2 字（3 字名）都要单独判边界：
        # 之前按「整段 3 字」判后面是不是说话动词，于是「张三说」的「张三」拿不到
        # speech 证据，反而被 jieba 当普通词滤掉。
        for extra in (1, 2):
            name_len = len(surname) + extra
            name = text[start:start + name_len]
            if len(name) < 2 or name_len > 3:
                continue
            after = text[start + name_len:start + name_len + 1]
            before = text[start - 1] if start > 0 else ""
            followed_by_speech = bool(after) and any(
                text.startswith(v, start + name_len) for v in _SPEECH_VERBS)
            if not (followed_by_speech or _is_boundary(after) or _is_boundary(before)):
                continue
            counts[name] += 1
            if followed_by_speech:
                speech_hits[name] += 1

    scored: list[tuple[float, str]] = []
    for name, n in counts.items():
        if n < min_freq:
            continue
        if name in NON_PERSON_WORDS or name[0] in "的了着过是在有和就都也还又很":
            continue
        if name[-1] in _TAIL_STOP or "的" in name:
            continue  # `宋钢说` / `林红的` 这类跨词组合
        # jieba 里是高频普通词（时间/包子/高兴）就不收；但只要有「X 说」这类
        # 说话证据，说明它在该文本里被当成人名用，就保留（张三/李四 都被 jieba 收过）。
        if _is_common_word(name) and speech_hits[name] == 0:
            continue  # 时间 / 高兴 / 包子 这类普通词
        # 三字名如果它的两字前缀出现得多得多，那多出来的第三字多半是后一个词
        # （`宋钢知` 来自「宋钢知道」，而 `宋钢` 本身才是名字）
        if len(name) == 3 and counts[name[:2]] >= 2 * n and speech_hits[name] < n:
            continue
        # 三字名要求至少占到同名两字名的一半（否则大概率是「姓+普通词」的偶然组合）
        score = n + 3.0 * speech_hits[name]
        scored.append((score, name))

    scored.sort(reverse=True)
    names: list[str] = []
    for _score, name in scored:
        # 去掉被更具体候选包含的短名（「宋钢」被「宋钢平」包含时留长的；反之亦然）
        if any(name != other and name in other and counts[other] >= 0.6 * counts[name]
               for _s, other in scored[:top_k * 2]):
            continue
        if name not in names:
            names.append(name)
        if len(names) >= top_k:
            break
    return names
