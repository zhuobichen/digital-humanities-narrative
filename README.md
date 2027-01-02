# 数字人文叙事 AI 分析引擎

> 基于大语言模型的叙事文本分析：人物关系网络抽取与可视化、人物画像与叙事生成。

## 功能

- **人物关系网络**：从文本中抽取人物关系，生成交互式关系图（vis-network）
- **人物画像**：LLM 驱动的角色分析
- **叙事生成**：AI 叙事报告与命运推演

## 入口

| 入口 | 说明 |
|------|------|
| `ai_cli.py` | 终端 CLI（typer + rich，美观排版） |
| `app.py` | Streamlit Web 界面 |
| `examples/` | 示例分析（如名著人物关系网络） |

## 技术栈

Python（Streamlit / NetworkX / Typer）+ 前端 React（Vite + TypeScript）。

## 示例

```bash
python ai_cli.py --help
python ai_cli.py analyze sample.txt --book sanguo --output sample
streamlit run app.py
```

请先将 `sample.txt` 换成本机 UTF-8 文本。CLI 和上传接口均使用严格人物词典，支持 `hongloumeng`、`sanguo`、`shuihu` 和 `longzu`。旧界面中的“自动推断”和“西游记”没有对应词典，现已移除。非空短句会保留。CLI 在 `outputs/` 写入同名 HTML、JSON 报告，重名会增加序号。`--output` 只接受文件名前缀。

**数据去向**　CLI 和上传分析任务读取环境变量及 `.env`。设置 `DEEPSEEK_API_KEY` 后将启用远程模型，分析内容可能发往外部服务。处理敏感文本前请确认未配置该变量。SQLite 保存任务状态与已生成的结果，进程退出不会自动恢复未完成的计算。

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173` | CORS 白名单，逗号分隔。原来是 `*`（配合 `allow_credentials=True` 实际会被浏览器拒绝） |
| `MAX_UPLOAD_MB` | `5` | 上传 txt 上限，超了返回 413，不会整份读进内存 |
| `TASKS_DB_PATH` | `tasks.db` | 任务状态 SQLite 路径。原来是进程内 dict：多 worker 不共享、重启即丢 |

> 说明：SQLite 能持久化任务记录。多 worker / 多实例部署仍应换 Redis/Postgres 或独立任务队列。

## 质量与回归（2026-11-11 迭代）

### 测试

```bash
pip install -r requirements.txt && pip install pytest
python -m pytest tests -q      # 146 passed
```

- `tests/conftest.py` 提供 NER / 别名 / 关系 / 事件 / 画像 / 链路的夹具。
- `tests/test_alias_rules.py` 覆盖别名合并与非人物过滤。
- `tests/test_sentence_relations.py` / `tests/test_directed_relations.py` 覆盖句级共现与有向关系。

### 依赖是可选的，不是硬门槛

| 依赖 | 缺失时行为 |
|---|---|
| spaCy 及 `zh_core_web_sm` | 打 `RuntimeWarning` 并降级为**词典模式**，流水线照常跑 |
| chromadb（RAG / 多智能体沙盘） | API 正常启动，`/api/v1/simulation/run` 返回 503 并说明缺哪个包 |
| `python-multipart` | 必需，缺失时 FastAPI 导入即报错（已写进 requirements） |

### 本版修的问题（都有实测依据）

| 问题 | 表现 | 处理 |
|---|---|---|
| 测试收集失败 | 7 个 fixture 未定义，pytest 全红 | 新增 `conftest.py` |
| 规则分支缺证据句 | 关系的 `context_snippet` 恒为空 | 规则分支也写窗口原文；去重改为每对保留 2 条 |
| `presence_ratio` 单位错 | 长文只有 1 段，任何角色都显示 1.0 | 改为"出现过的人数/总段数" |
| 角色判档全成主角 | 同上，阈值永远命中 | 单段文本改用"出现次数占全体比重"分档 |
| 别名不合并 | 诺诺/陈墨瞳、昂热/校长 各算一人 | `explicit_mapping` 支持 `角色 → [别名]`，冲突会报错而不是静默覆盖 |
| 地名进人物网络 | `卡塞尔`（学院名）被当作人物节点 | `src/base/entity_filter.py` 按作品停用 |
| 关系是"共现网络" | 100 字窗口步长 20，人人两两相连，85% 是 `association` | 改为**句子级共现 + 谓词类型**（`src/network/sentence_relations.py`），每条边带原句证据 |
| 别名替换残留 | 占位符方案在 Windows 上会带入换行，正文出现 `___` | 改为"按长度降序单遍替换"，无需占位符 |

### 《龙族1·火之晨曦》前 6 章实测（30,191 字，13 人）

| 指标 | 改前（窗口共现） | 改后（句级 + 谓词） |
|---|---|---|
| 关系 | 115 → 71 | **21** |
| `association` 占比 | **88%**（101/115） | **19%**（4/21） |
| 关系类型 | 2 种 | **6 种**（social 7 / dialogic 5 / hostile 3 / association 4 / kinship 1 / affection 1） |
| 图谱密度 | 0.40–0.56 | 0.38（边数降 70%，密度只反映可连对数不完全可比） |
| 证据覆盖 | 100% | 100% |
| 画像种类 | 1 | 3 |
| 角色分布 | 全部 protagonist | 1 主角 / 2 minor / 10 background |

典型边（含证据句）：

```
路明非 —[social]— 陈墨瞳   权重 26  «QQ上一个大脸猫头像跳闪起来，名字是"陈墨瞳"…»
路明非 —[dialogic]— 陈雯雯 权重 23  «…问陈雯雯明天晚上要不要参加文学社的活动»
路明非 —[kinship]— 路鸣泽 权重 20  «托那笔钱的福，路明非可以上私立贵族高中…»
路明非 —[hostile]— 诺顿    权重 8  «如果诺顿亲眼看见路明非的操作…只会骂一句"变态"»
```

## 有向关系（P2，2026-11-11）

边现在是**有向的**：`主体 —[类型]→ 客体`，方向来自句内语序，类型来自谓词词典
（`src/network/directed_relations.py`）。

### 为什么没用 LTP / HanLP

实测记录（本机）：

| 检查 | 结果 |
|---|---|
| `curl https://huggingface.co/LTP/small/resolve/main/config.json` | **000**（不可达） |
| `curl https://hf-mirror.com/...` | 307（镜像可用，模型 172 MB） |
| 装 `ltp` | 成功，但同时升级 **transformers 5.22.2** |
| LTP + transformers 5 | `BertTokenizer has no attribute batch_encode_plus` → 不兼容 |
| 装回旧版 transformers | 会牵连用户已装的 **torch 2.14.1+cpu** |

→ 结论：在这台机器上句法模型这条路当前走不通，已回滚 ltp/transformers/safetensors 的安装。

### 现在的做法（零模型、可离线）

1. `jieba.posseg` 分词 + 词性
2. 同句两两相邻人物配对，**语序在前的是主体**
3. 动词在两位人物之间或紧随其后（中文"对X说"动词后置）都能取到
4. 动词 → 关系类型；取不到动词再退回句级谓词

### 验收

| 指标 | 结果 |
|---|---|
| 人工标定 8 句方向 | **8/8 = 100%** |
| 人工标定 8 句类型 | **8/8 = 100%** |
| 龙族前 6 章（13 人） | 有向边 **53** 条，带具体类型 **27** 条（51%），其余 26 条是 `association` |
| pytest | **46 passed** |

> 这条验收线偏乐观：标定句是照着"主谓宾"写法的典型句。真实长文里 `association`
> 仍占一半，因为大量句子是"两个人名同现 + 没有谓词"（如"路明非和陈雯雯的对话记录"）。

---

## LLM 复核候选边（可选）

`src/network/llm_verifier.py`：规则版先给候选边，模型只回答「这条关系在证据句里成立吗、
类型对不对」，比从零抽取便宜。

```python
from src.network.relations import LLMRelationshipExtractor
from src.network.llm_verifier import review_candidates, summarize_review

verifier = LLMRelationshipExtractor()          # 无 key 时 available=False
kept = review_candidates(verifier, candidates) # 无 key 时原样返回，不发任何请求
print(summarize_review(candidates, kept))
```

### 复核强度（strict / normal / loose）

模型对不同"弱关系"的容忍度差别很大，所以把判定标准做成参数：

| 强度 | 规则 | 适合 |
|---|---|---|
| `strict`（默认） | 只保留模型判成立的边 | 互动/剧情分析 |
| `normal` | `association` 一律保留，其余以模型为准 | 通用 |
| `loose` | 只剔除明显误判（数值当人物、假设语气、转述、比喻） | 社交网络分析 |

### 一次真实判定（53 条候选，模型逐条读证据句）

| 强度 | 保留 | 剔除 | `association` 占比 |
|---|---:|---:|---:|
| 不复核 | 53 | 0 | 49% |
| `strict` | **20** | 33 | 50% |
| `normal` | **36** | 17 | 72% |
| `loose` | **45** | 8 | 51% |

> 这次判定由 DSH 里的一个空白会话完成（本地脚本抽候选 → 会话逐条判 → 回写 JSON），
> 不是本文档作者手判。模型比人工严格得多：人工判不成立的 11 条它全判不成立，
> 另外还判掉了 22 条人工保留的弱关系（单方评价外貌、同校而已、对比提及、军事比喻等）。

### 在《龙族》前 6 章上的复核结果（人工充当复核方，逐条读证据句判定）

| 指标 | 结果 |
|---|---|
| 候选边 | 53 |
| 判定后保留 | **42**（剔除 11 条 = 21%） |
| 类型被纠正 | **16** 条 |
| 模型判不成立的主因 | "两人只是同句出现，没有互动"（9/11） |

被剔除的典型例子：

| 边 | 原文依据 | 剔除理由 |
|---|---|---|
| 零 → 路明非 | "出枪速度**为零**" | "零"是数值，不是人物 |
| 陈雯雯 → 路明非（affection） | "**如果**陈雯雯…喜欢路明非三年了" | 假设语气，未发生 |
| 路明非 → 陈雯雯（hostile） | "路明非上去**打岔**" | "打岔"是想听她说话，不是冲突 |
| 路鸣泽 → 路明非（kinship） | "…让路鸣泽一时没忍住笑了起来" | 同场笑，无亲属表述 |

> 注意：这次复核由人工完成（逐条读证据句），不是模型跑出来的。
> 换到真实模型上，数字会变——收录这个结果是为了证明**复核这一步有实质收益**，
> 以及给 `llm_verifier.py` 的接口定下输入输出。
> 类型细化仍需真的句法或 LLM 抽取器；`directed=False` 可退回句级版本做对比。

---

## 长文本实测：《遮天》（辰东，698 万字）

比《龙族》样本大 40 倍的语料，用来验证"没有现成人名词典"时能不能跑。

### 自动抽人物（`src/base/entity_extract.py`）

没有 `LONGZU_MAPPING` 这类人工表时，先用 jieba 的 `nr` 标签抽候选，再用三个信号过滤：

| 信号 | 作用 |
|---|---|
| 说话归属 | 「候选 + 说道/问道/笑道」的次数——小说里人物一定说话 |
| 动作主体 | 「候选 + 看着/转身/点头」的次数 |
| 多标签 | 同一个串在别处被标成 v/n（如「冷笑」「巴掌」）→ 判死 |
| 后缀 | 家/门/宗/族/派/经/诀/术 → 判死 |
| 碎片合并 | 「姬紫」是「姬紫月」的子串 → 并入长名 |

1,200,000 字样本：`nr` 候选 2004 个 → 过滤后 **54 人** → 人工过一眼再清 19 个 → **35 人**。

### 结果

| 口径 | 人物 | 关系边 | 垃圾边占比 | 密度 | 主角 | 耗时 |
|---|---:|---:|---:|---:|---|---:|
| 自动（未清洗） | 54 | 626 | **33%** | 0.162 | 叶凡 ✓ | 21.1s |
| 自动 + 人工清洗 | 35 | 366 | **0%** | 0.177 | 叶凡 ✓ | 19.3s |

清洗后类型分布：`association` 152 / `dialogic` 90 / `affection` 48 / `hostile` 37 /
`social` 26 / `collaborative` 10 / `hierarchical` 3；证据覆盖 **100%**。

垃圾节点长这样（进图后会污染所有中心性指标）：

```
叶凡 →[association]→ 巴掌    «…裂缝末端已不足巴掌宽»
叶凡 →[association]→ 明白    «唯有叶凡明白，金刚宝杵最后的一丝神力…»
叶凡 →[association]→ 向前走  «这时叶凡忽然向前走去»
叶凡 →[association]→ 冷笑    «叶凡站在远处，脸上带着淡淡地冷笑»
```

### 这次暴露的两个新问题（未修）

1. **时间线模块在长文上基本失效**：120 万字只抽出 **1 个事件**。
   `TimelineExtractor` 依赖句内的显式时间词，网文里"三日后""次日"这类写法覆盖不到。
2. **别名仍靠人工表**：`黑狗` 与 `黑皇` 是同一只（原文"大黑狗…张五爷领回来的"），
   自动模式下会算成两个人。`LONGZU_MAPPING` 那种表能解决，但每本书都要写一遍。

## 情态门：条件 / 否定 / 转述 / 愿望不算「已发生」（2027-01）

事件判据只看「句子里有没有动作词」，所以假设句也会命中：

```
许舟若肯救阿禾，两家便能和好。      ← 有动作词「救」，但它没发生
```

原报告的验收要求是「第二句表达条件，**已发生的救援为零**」。现在每个事件、每条关系
都带 `modality`，**下游默认只认 asserted**。

### 判据

`src/base/modality.py`，词面规则（不联网、不调模型），按优先级先匹配先赢：

| 取值 | 含义 | 词表（节选） |
|---|---|---|
| `conditional` | 条件、假设 | 如果 / 要是 / 倘若 / 假如 / 假使 / 万一 / 如若 / 若 / 一旦 |
| `reported` | 转述、传闻 | 听说 / 据说 / 据传 / 传闻 / 传言 / 传说 / 转述 / 「说，」「说：」式引语框架 |
| `wish` | 愿望 | 但愿 / 希望 / 盼望 / 祈愿 / 希冀 / 巴不得 |
| `negated` | 否定、未发生 | 没有 / 不曾 / 未曾 / 未能 / 并未 / 尚未 / 从未 / 不再 / 未（除「未来」） |
| `asserted` | 已发生（默认值） | 其余全部 |

词表刻意保守：**宁可漏判成 asserted，也不要把正常陈述误判成否定**——误判会静默
吞掉真事件，比漏判更糟。所以不收「不」单字（「不满」「不错」会被误杀），
「未」排除「未来」。已知局限写在模块 docstring 里：只按句判、不切句内小句。

### 下游怎么用

| 计算 | 默认输入 | 开关 / 可查字段 |
|---|---|---|
| 因果链、叙事弧、命运预测、故事生成 | asserted 事件 | `include_non_asserted=True` |
| 关系网络、时间轴图谱、密度/中心性 | asserted 关系 | `include_non_asserted=True` |
| 事件全量（含条件/否定/转述） | — | `result.events`（每条带 `modality`）、`modality_counts`、`asserted_event_count` |
| 被挡下的关系 | — | `result.relations_excluded`、`relation_modality_counts` |

- 事件**不删除**：`events` 始终是全量，按 `modality` 字段自己筛。
- 关系**不悄悄丢**：进图的在 `relations`、被挡的在 `relations_excluded`。
- 开关两个位置：`NarrativePipeline(include_non_asserted=True)` 或
  `RunConfig(include_non_asserted=True)`（后者只有显式 True 才透传）。
- `quick_analysis()` 的 `num_events` 改成断言数，另给 `num_events_all` 与 `modality_counts`。

### 实测：三章演示（`tests/test_event_modality.py::DEMO`）

| 句子 | 情态 |
|---|---|
| 渡口，阿禾向许舟求助。 | `asserted`（求助是已发生的互动，且与「救援」分列） |
| 许舟若肯救阿禾，两家便能和好。 | `conditional` |
| 次日，许舟救了林禾。 | `asserted` |
| 林禾没有答应许舟的请求。 | `negated` |
| 原来阿禾就是林禾。 | （无动作词，不产事件） |
| 三年前，许舟曾被阿禾救起。 | `asserted` |

事件 5 条 = asserted 3 / conditional 1 / negated 1；**asserted 的救援恰好 2 条**（求助不算救援）。
关系 5 条，默认进图 3 条、`relations_excluded` 2 条（conditional 1 + negated 1）。
因果链 / 叙事弧跟着 asserted 走（3 条）。

### 没做 / 局限

- 人物画像（`presence_ratio`、`total_mentions`）**不按情态过滤**：它统计的是「文本里
  被提到」，不是「发生在他身上的事」；按情态过滤会让「他从没救过人」里的人物凭空
  消失。基于事件的统计请看 `modality_counts`。
- 情态只到句级。句内小句混排（「他没说许舟救了阿禾」）会整句判 negated。
## 证据坐标：事件与关系都能回指原句（2027-01）

`run_document` 原来只把坐标留在**块**（章/段）级，`events`/`relations` 自己没有位置，
所以界面/报告没法「点开一条关系查到原句」。现在两层都带坐标。

### 契约（硬）

| 字段 | 含义 |
|---|---|
| `Event.span` | 事件所在句在**原文**里的 `(start, end)`，Unicode 码点、左闭右开 |
| `Event.quote` | 原文切片，`raw[span[0]:span[1]] == quote` 必须成立 |
| `Relation.evidence` | 证据句列表 `[{span, quote, modality, chunk_index}]`，**一对人物多次互动就多条** |
| `result.coordinate_note` | 这次为什么没有坐标（空串 = 坐标可用） |

测试逐条断言（`tests/test_evidence_spans.py`）：中文、标点（。！？「」）、换行都在切片内
原样保留；坐标必须整段落在某个段落内（跨段即算错）；emoji 存在时下标仍是码点不是 UTF-16。

### 能跑的例子：从图上一条边查到原句

```python
doc = parse_document(raw)
res = run_document(doc, RunConfig(pipeline=NarrativePipeline(...), verbose=False))

for rel in res.relations:                     # 图里的边就是这些关系
    for ev in rel.evidence:
        assert raw[ev.span[0]:ev.span[1]] == ev.quote      # 回指原句，逐字对齐
```

`tests/test_evidence_spans.py::test_graph_edge_can_be_traced_back_to_the_original_sentence`
就是拿**末帧时间轴图谱的每条边**反查 `relations`，再逐条回切原文的。

### 已分段输入不伪造坐标

`run(list[str])` 没有原文可回切：`Event.span is None`、`Event.quote` 退回句子本身
（旧语义），关系证据的局部下标也一律置 None——局部下标不是原文坐标，不能冒充。

### 别名替换时的坐标怎么来的

流水线为了分析会把「阿禾」换成「林禾」。换完如果只留新文本，坐标就没法换回原文，
`quote` 也会变成改过的称呼。所以替换在 `src/base/offset_map.py` 里做，**同时产出
一张 `新文本第 i 字 ← 原文哪一段` 的映射表**：

```python
from src.base.offset_map import apply_aliases
m = apply_aliases("阿禾来了", {"阿禾": "林禾"})
m.text              # '林禾来了'
m.to_source(0, 2)   # (0, 2) → 原文的「阿禾」
m.mentions()        # [{'span': (0, 2), 'raw_name': '阿禾', 'canonical_name': '林禾'}]
```

替换语义与旧的「逐别名按长度降序 `str.replace`」逐字一致（有测试锁定），
所以分析结果不变，只是多了坐标。原文被视为**只读**：任何 `quote` / `span` / 证据都
从原文切，绝不来自被替换后的文本。
## 别名归一：不再改写正文（2027-01）

旧实现按别名表**依次替换正文**（`阿禾 → 林禾`），后续步骤看到的都是改过的文本：
事件里写着「许舟救了林禾」，可原文是「阿禾」。这与「原文只读、提及位置关联人物 ID」
相反，也是报告里点名的那条。

### 做到了第 1 条（底线，有测试）

**所有 `quote` / `span` / 证据一律取自原文，不来自被替换后的文本。**
替换只发生在「分析用的副本」上，`src/base/offset_map.py` 同步产出「新文本 → 原文」
的下标表，于是：

| 字段 | 内容 |
|---|---|
| `Event.quote` | 原文切片，原文写「阿禾」就是「阿禾」 |
| `Event.raw_text` | 有原文坐标时同 `quote`（事件文本也回到原话） |
| `Event.span` | 原称谓在原文里的坐标 |
| `Relation.evidence[*].quote` | 证据原句，原称谓不被替换 |

测试：`tests/test_alias_original_text.py`
（`test_quotes_keep_the_original_mention_instead_of_the_canonical_name` /
`test_no_quote_or_evidence_comes_from_the_rewritten_text`）。

### 也做了第 2 条的一半：事件/证据能同时拿到原称谓与规范名

新增 `Mention`，挂在 `Event.mentions` 和 `Evidence.mentions` 上：

```python
event.mentions
# [Mention(raw_name='许舟', canonical_name='许舟', span=(89, 91)),
#  Mention(raw_name='阿禾', canonical_name='林禾', span=(93, 95))]
```

- `raw_name` 是原文里的原称谓，`canonical_name` 是归并结果，`span` 指回原称谓；
- 本来就叫规范名的提及也记一条（`raw_name == canonical_name`）；
- 没有原文坐标（已分段输入）时 `mentions == []`——没有位置就不谈"哪个位置的原称谓"。

### 没做到的那一半（待做，不半改）

「提及作为一等公民」还没做：`characters` 仍然只是一份**规范名集合**（`list[str]`），
没有全局提及表；`CharacterProfile.total_mentions` / `presence_ratio` 仍在改写后的
文本上统计；图谱节点仍是规范名，没有 mention 节点/边。

卡在哪：`NamedEntityRecognizer.extract_characters(text)` 返回的是去重后的 `list[str]`，
要让它返回「带位置的提及」得改 `src/base/ner.py` / `entity_extract.py` 的签名，
并连带改 `entity_filter`、`alias.resolve_aliases` / `merge_aliases`、
`graph.build_network`、`profiler.profile_all` 的入参，以及 API / CLI / Streamlit /
`scripts_*.py` 全部调用点。那是换一套实体抽取与图谱契约，不是这一轮"不改引擎"能收敛的，
所以只做了上面两条，剩下的挂在这里。

## 没有人物表、也没装 spaCy 时，人物从哪来（2027-01）

真机实测（《兄弟》43 万字）：机器上没装 spaCy 中文模型、调用方也没传人物表时，
后端降级成词典模式而词典是空的 → `characters=[]` → 关系图、画像、命运预测全空。
结果对象本身看不出原因，读者会以为「这本书没有人物关系」。

现在加了一层**本地人名发现**（`src/base/name_discovery.py`，纯标准库 + 可选 jieba）：

1. **姓氏候选**：常见单姓 + 1~2 字；复姓单独列（欧阳/司马/上官/诸葛…）。
2. **对话提示候选**：`X 说/道/问/喊/叫` 里的 X —— 这一条是为了捞不走姓氏的名字
   （「李光头」「童铁匠」）。
3. **过滤**：跨词组合（`宋钢说`、`林红的`）、jieba 高频普通词（`时间`、`高兴`、`包子`）、
   骂人话与称谓词一律剔除；有「X 说」证据的，即使 jieba 当普通词也保留（`张三`/`李四`）。

**给出来的是候选，不是权威词典**：结果里会写一条 `analysis_notes`：

> 人物是从正文自动发现的候选（没有提供人物表，也没有可用的 NER 后端）：李光头、宋钢…。
> 这些名字可能有误判或漏掉别称，核对后再用于结论；要精确请显式传人物表。

开关：`NarrativePipeline(auto_discover_names=False)` 可关掉；`discover_min_freq`
默认按文本长度自适应（长文 10 次、短文本 2 次）。

### 实测：《兄弟》（余华，43.3 万字，本地样本不进仓库）

| 场景 | 结果 |
|---|---|
| 给 8 人表 | 人物 8/8；事件 7,154；关系 2,239（排除 951）；证据 2,610 条，回切失败 0 |
| **不给人物表**（自动发现） | 人物 15 个（前 15 里全是书里的人物/绰号）；事件 7,647；关系 2,765（排除 1,297）；证据 3,275 条，回切失败 0 |
| 耗时 | 解析 0.04s + 分析 9~11s |

`scripts_run_epub.py` 是这次的通用入口（EPUB/TXT 都吃）：

```bash
python scripts_run_epub.py 书.epub                       # 自动发现人物
python scripts_run_epub.py 书.epub --chars 李光头,宋钢,林红 --out out.json
```

### 这次实测顺带修掉的两个问题

1. **证据重复计数**：56 条关系的 `evidence` 里有重复 span（最长一条 5 条证据里 4 条是
   同一句）。现在按 `(span, quote)` 折叠证据、按 `(source, target, type, 证据位置)`
   折叠整条关系；**同一对人物在不同句子的互动仍各自保留**。
2. **空关系图没解释**：见上文的 `analysis_notes`。

### 仍然没解决的

- 关系类型仍靠动词词表，精度有限：全库实测 association 61% / dialogic 23.4% / affection 6.6% /
  hostile 3.6% / kinship 2.1% / social 2.0% / hierarchical 0.8% / collaborative 0.6%。
  **之前这里写「几乎全是 association」是错的**（当时只看了证据最多的前 10 条），已按实测更正。
  hostile 这类更容易误判：第三方施事（「三个中学生扇他们的脸」）会被算成两人之间的边。
  想回答「这两人什么时候闹翻」，用 `scripts_relation_arc.py` 看证据分布，别依赖类型标签。
- `reported`（转述）占事件 22%：书里大量「他说…」被挡在「已发生」之外，规则是保守的，
  但挡对了多少需要人工标注才知道。
- 事件判据仍是词表：表外动作不产事件；单字动作要配合已知人物表。

## 难例集 v1：120 条（20 类 × 6），只报基线、不当门禁（2027-01）

`tests/fixtures/hard_cases.json` + `scripts_eval_hard_cases.py`。
**为什么不是"必须全绿"的测试**：现在的实现离句法级还远，把 120 条钉成断言只会逼着人把
断言放宽到失去意义。它的用途是——改关系抽取 / 情态规则前后各跑一次，看**哪几类涨了、
哪几类退步**。

```bash
python scripts_eval_hard_cases.py        # 分类报表
python scripts_eval_hard_cases.py -v     # 打印每条失败原因
python scripts_eval_hard_cases.py --json out.json
```

### 基线（2027-01-02 第二轮，本机无 spaCy，人物表按用例给定）

| 类别 | 通过率 | 这一轮做了什么 |
|---|---|---|
| 同名异人 / 零主语 / 把字句 / 双重否定 / 倒叙时间 / **相对时间有锚点** / 代词与自称 / 地点与组织 / 官职称谓 / 长程共指 / 主动直陈 | 100% | 相对时间从 33% 抬到 100%：`三天后/半个月前/第二天/两个月以后` 这类按单位换算；`去/见/遇` 补进单字动作表（**不收「来」**，「原来/后来」会误触发） |
| **别名揭晓** | **83%**（修前 17%） | 新增 `src/base/identity_claims.py`：只认明确揭晓句式（原来A就是B / 本名 / 原名），两边都必须是已知人物，结果当**可撤销候选**并入别名组，原文不改 |
| 被动句 / 条件 / 否定+转述 | 83% | 被动：两人之间出现「被」就翻转方向 |
| 否定 / 转述 / 旁人提及 / 一句多事件 | 67% | 句子下切到**小句**（`src/base/clause.py`）：一句多事件 0%→67%、转述 33%→67% |
| 愿望 | 50% | 情态叠加时优先级仍不稳 |

合计 **105/120 = 88%**（第一轮 74% → 加小句/揭晓/时间后 88%）。

### 三个仍需处理的大坑

1. **转述 67%**：`张三说李四偷了钱` 现在能切出转述内容，但「他说他救了人」这类无标点的间接引语还判 asserted。
2. **愿望 50%**：`希望/盼着` 与条件句叠加时优先级不稳。
3. **一句多事件 67%**：按逗号切分能覆盖多数，但「张三把门推开走了出去」这种连动句仍只出 1 个事件。

### 已知会被这条报表量出来的三个大坑

1. **一句多事件 0%**：`张三骂了李四，又打了李四。` 只出 1 个事件。要按小句切分并各自判情态。
2. **别名揭晓 17%**：`原来阿禾就是林禾` 需要专门句式识别 + 可撤销的合并记录（原报告 PR4）。
3. **转述 33%**：`张三说李四偷了钱` 里「说」后面才是转述内容，整句判 asserted 会把传闻当事实。
