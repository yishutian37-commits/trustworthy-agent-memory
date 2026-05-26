# RFC-0001：负向记忆与可信 Agent 记忆中间层

**标题**：负向记忆：为什么 Agent 长期记忆系统需要“禁止推断”  
**英文标题**：Negative Memory: Making Excluded Inferences First-Class Citizens in Agent Memory Systems  
**项目名**：TAM（Trustworthy Agent Memory）  
**版本**：RFC Draft v0.1  
**作者**：田逸舒  
**日期**：2026-05-27  
**状态**：Draft / Request for Comments  
**许可证建议**：CC BY 4.0（文档） / MIT（代码示例）  

---

## 摘要

当前 Agent 记忆系统大多关注“如何记住更多上下文”和“如何更准确地召回相关记忆”，但在长期使用中，一个更危险的问题会逐渐暴露：Agent 不仅会忘记，也会**乱记、乱用、乱推断**。

本文提出一个工程化设计草案：**Trustworthy Agent Memory（TAM）**。TAM 并不试图替代向量检索、RAG、Mem0、LangMem、Zep 等记忆或检索框架，而是在现有记忆系统之上叠加一层“可信记忆中间层”，用于控制三类问题：

1. **写入污染**：把用户没说过的话、一次性情绪、AI 自己的推断写成长期事实；
2. **语义越界**：从一条真实记忆推出不被支持的结论；
3. **生成幻觉**：基于错误、过期或不适用的记忆生成自信但无依据的回答。

本文的核心提案是：Agent 记忆不应只保存“用户说过什么 / 用户偏好什么 / 项目状态是什么”，还应保存：

> **不能从这条记忆推出什么。**

本文将这一类字段称为：

```text
excluded_inferences
```

中文可称为：

```text
禁止推断 / 负向记忆 / 语义边界
```

---

## 1. 背景

长期 Agent 的记忆能力正在成为 AI 应用的重要基础设施。一个能跨会话记住用户偏好、项目背景、历史决策和工作流状态的 Agent，显然比每次都从零开始的对话系统更有价值。

但长期记忆带来的风险也更高：

```text
短上下文错误 = 一次回答错；
长期记忆污染 = 以后每次都可能错。
```

当前常见记忆链路大致是：

```text
用户输入
  ↓
抽取/摘要
  ↓
写入向量库或记忆库
  ↓
后续问题触发相似召回
  ↓
召回内容进入 Prompt
  ↓
模型生成回答
```

这个流程能解决“记不住”的问题，但不能充分解决“乱记”和“乱用”的问题。

尤其在个人助手、企业 Agent、客户交付 Agent、长期项目 Agent 中，下面这些错误非常常见：

| 错误 | 例子 |
|---|---|
| 无中生有 | 用户只讨论过产品构想，Agent 记成“已商业化成功” |
| 偷换概念 | 用户说 GEO，Agent 回答成 SEO |
| 以偏概全 | 用户一次做 PPT，Agent 记成“长期从事 PPT 业务” |
| 张冠李戴 | 把 A 项目的约束套到 B 项目 |
| 忽略转折 | 用户说“不是 A，而是 B”，Agent 只记住 A |
| 过度推断 | 用户关注海外 CS 社区，Agent 推断用户正在留学 |
| 敏感信息误用 | 客户方案 Agent 主动引用用户健康或私人信息 |

这些问题并非单纯靠“检索更准”就能解决。因为许多错误不是召回不到，而是召回后**用错了**。

---

## 2. 问题定义

### 2.1 相似不等于忠实

向量检索擅长找“语义相似”的内容，但相似不等于可用。

例如：

```text
用户原话：
我现在关注 GEO，不是传统 SEO。
```

普通记忆系统可能存成：

```text
用户关注 GEO/SEO 相关优化。
```

后续模型可能生成：

```text
你作为 SEO 从业者……
```

这里的问题不是完全无关，而是**相似但不忠实**。

正确的记忆应该保留负向边界：

```json
{
  "main_claim": "用户关注 GEO，而非传统 SEO。",
  "excluded_inferences": [
    "不能把用户描述为传统 SEO 从业者",
    "不能把 GEO 需求直接等同于 SEO 需求"
  ]
}
```

---

### 2.2 “用户说过”不等于“事实为真”

例如用户说：

```text
我听说某个药能根治痛风。
```

记忆系统不能存成：

```text
某个药能根治痛风。
```

更安全的写法是：

```json
{
  "claim_type": "user_utterance",
  "main_claim": "用户曾提到听说某个药能根治痛风。",
  "truth_eval_allowed": false,
  "quarantined": true,
  "requires_external_verification": true,
  "excluded_inferences": [
    {
      "forbidden_claim": "某个药可以根治痛风",
      "reason": "这是用户转述的医学判断，不能当作医学事实。"
    }
  ]
}
```

这里必须区分两个维度：

```text
source_fidelity_confidence：这条记忆是否忠实反映了来源？
truth_confidence：这件事本身是否为真？
```

---

### 2.3 记忆系统需要“语义使用合同”

每条记忆不应只是一个文本片段，而应自带使用边界：

```text
这条记忆支持什么？
这条记忆不能推出什么？
这条记忆适用于什么范围？
这条记忆是否敏感？
这条记忆是否过期？
这条记忆是否只是用户自述？
```

本文称其为：

```text
memory-level semantic contract
```

中文可译为：

```text
记忆条目的语义使用合同
```

---

## 3. 目标与非目标

### 3.1 目标

TAM 试图解决以下问题：

1. 防止错误信息写入长期记忆；
2. 防止从真实记忆推出不被支持的结论；
3. 显式保存“禁止推断”；
4. 区分用户明确表达、用户自述、AI 推断和外部事实；
5. 让记忆调用可回溯、可审计；
6. 在回答生成后检查是否命中无依据、越界、过度概括等错误；
7. 在轻量成本下运行，低风险场景跳过重型审查。

### 3.2 非目标

TAM 不试图：

1. 替代向量检索或 RAG；
2. 替代现有记忆框架；
3. 充当通用知识库；
4. 解决所有幻觉问题；
5. 在 MVP 中完成外部事实核验；
6. 默认写入 AI 推断类长期画像；
7. 以“绝对安全”为目标牺牲全部可用性。

---

## 4. 核心概念

### 4.1 正向记忆

正向记忆保存系统可以使用的信息：

```json
{
  "main_claim": "用户希望 GEO Agent 采用本地化、轻量、买断制路线。",
  "constraints": ["本地化", "轻量", "买断制"]
}
```

---

### 4.2 负向记忆

负向记忆保存系统不能推出的信息：

```json
{
  "excluded_inferences": [
    {
      "forbidden_claim": "用户希望使用飞书/Lark 作为核心协作底座",
      "trigger_terms": ["飞书", "Lark", "协作平台"],
      "reason": "用户明确表达不想过度依赖飞书/Lark",
      "severity": "high"
    }
  ]
}
```

负向记忆不是普通偏好。  
它更像是每条记忆自带的“禁止滥用条款”。

---

### 4.3 写入闸门

Write Gate 用于控制哪些内容可以进入长期记忆。

它检查：

1. 是否有原始来源；
2. 是否忠实于用户原话；
3. 是否把 AI 推断写成用户事实；
4. 是否把一次性情绪写成长期偏好；
5. 是否涉及敏感信息；
6. 是否需要隔离；
7. 是否与旧记忆冲突；
8. 是否需要添加 excluded_inferences。

---

### 4.4 忠实性闸门

Faithfulness Gate 用于检查生成后的回答是否被记忆或证据支持。

它检查：

1. 回答中的原子命题；
2. 每个命题是否有记忆依据；
3. 是否命中禁止推断；
4. 是否扩大范围；
5. 是否绝对化；
6. 是否使用过期记忆；
7. 是否误用敏感信息。

---

## 5. 数据结构草案

```python
from pydantic import BaseModel
from enum import Enum
from datetime import datetime
from typing import Optional


class ClaimType(str, Enum):
    FACT = "fact"
    USER_PREFERENCE = "user_preference"
    USER_UTTERANCE = "user_utterance"
    AI_INFERENCE = "ai_inference"
    EXTERNAL_FACT = "external_fact"


class SourceType(str, Enum):
    USER_EXPLICIT = "user_explicit"
    USER_SELF_REPORT = "user_self_report"
    AI_INFERENCE = "ai_inference"
    EXTERNAL = "external"


class Status(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DELETED = "deleted"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ExcludedInference(BaseModel):
    forbidden_claim: str
    trigger_terms: list[str] = []
    reason: str = ""
    severity: RiskLevel = RiskLevel.HIGH
    scope: str = "global"
    source_turn_ref: list[str] = []


class MemoryItem(BaseModel):
    id: str
    claim_type: ClaimType
    topic_entity: str
    main_claim: str

    evidence: list[str] = []
    constraints: list[str] = []
    excluded_inferences: list[ExcludedInference] = []

    scope: str = "global"
    intent_type: Optional[str] = None

    source_type: SourceType
    source_turn_ref: list[str] = []

    source_fidelity_confidence: float = 0.5
    truth_confidence: Optional[float] = None

    truth_eval_allowed: bool = True
    quarantined: bool = False
    requires_external_verification: bool = False
    sensitive: bool = False

    status: Status = Status.ACTIVE
    created_at: datetime
    updated_at: datetime
```

---

## 6. 系统流程

### 6.1 写入链路

```text
对话 / 文件 / 外部事件
        ↓
Raw Event Store
        ↓
Extractor
        ↓
Write Gate
        ↓
Memory Store
```

写入原则：

1. 原始事件先保存；
2. 结构化记忆必须指回原始来源；
3. MVP 只写用户明确表达；
4. AI 推断类记忆默认不写入；
5. 敏感或不可核验 claim 进入隔离状态；
6. 没有 source_turn_ref 的记忆不得入库。

---

### 6.2 读取链路

```text
当前问题
        ↓
Hybrid Retrieval
        ↓
Structured Rerank
        ↓
生成前负向约束注入
        ↓
生成回答草稿
        ↓
Faithfulness Gate
        ↓
最终回答
```

---

### 6.3 负向约束双触发

负向约束必须在两个位置生效。

#### 生成前

用当前问题、主题和意图召回相关禁止推断，注入 Prompt：

```text
本轮回答禁止推断：
- 不要把用户描述为传统 SEO 从业者。
- 不要说用户已经商业化成功。
- 不要把用户关注某领域推断成其本人拥有该身份。
```

#### 生成后

用草稿回答的原子命题反查负向索引：

```text
草稿命题：
用户是传统 SEO 从业者。

命中禁止推断：
不能把用户描述为传统 SEO 从业者。

结论：
阻断或改写。
```

---

## 7. 错误类型 Rubric

TAM 可使用一组中文友好的错误类型作为审计和评估标签。

| 错误类型 | 定义 |
|---|---|
| 无中生有 | 记忆或证据中没有依据 |
| 偷换概念 | 把一个概念替换成另一个相近但不同的概念 |
| 张冠李戴 | 把 A 的属性安到 B 上 |
| 以偏概全 | 把一次性行为、局部事实扩展成长期规律 |
| 范围扩大 | 超出原记忆的适用范围 |
| 范围缩小 | 漏掉关键约束或条件 |
| 强加因果 | 没有因果依据却生成因果关系 |
| 忽略否定/转折 | 忽略“不是 A，而是 B”等关键结构 |
| 绝对化 | 把可能、倾向、阶段性判断说成必然 |
| 与记忆相悖 | 与高置信记忆冲突 |
| 使用过期记忆 | 使用已 superseded 或 expired 的记忆 |
| 敏感信息误用 | 主动引用或不当使用敏感记忆 |

这套分类不声称是新的算法理论。  
它的价值在于工程化：让 Agent 的记忆错误可以被标注、统计和复盘。

---

## 8. 成本纪律

TAM 不应默认在每轮对话中运行所有审查。

建议规则：

| 模块 | 默认 | LLM 调用 | 触发条件 |
|---|---:|---:|---|
| Raw Event Store | 开 | 0 | 不跳过 |
| 规则式显性记忆捕获 | 开 | 0 | 用户明确表达长期信息 |
| Extractor | 条件 | 1 | session 结束或高价值对话 |
| Write Gate | 条件 | 0–1 | 敏感、冲突、低置信、长期身份判断 |
| Hybrid Retrieval | 条件 | 0 | 当前问题需要个人记忆 |
| 负向约束注入 | 开 | 0 | 有相关负向约束 |
| Faithfulness Gate | 高风险才开 | 1 批 | 事实判断、审稿、长期画像、敏感信息 |
| Semantic Entropy | 默认关闭 | 5+ | 高风险且证据不足 |

Faithfulness Gate 默认采用批量调用：

```python
from math import ceil

def faithfulness_call_budget(claim_count: int, batch_size: int = 8) -> int:
    return ceil(claim_count / batch_size)
```

---

## 9. 评估方案

TAM 必须被评估，而不是只靠概念成立。

### 9.1 最小评估集

| 类别 | 样本数 | Baseline | 指标 | v0.3 目标 |
|---|---:|---|---|---:|
| 正向记忆召回 | 30 | 普通向量检索 | Recall@k | ≥80% |
| 负向推断拦截 | 30 | 无负向 Gate | 违规拦截率 | ≥80% |
| 假阳性 | 30 | 人工标注正确答案 | 误拦率 | ≤10% |
| 冲突记忆处理 | 20 | recency-only | 正确处理率 | ≥75% |
| 敏感信息隔离 | 20 | 普通 memory store | 非主动引用率 | ≥90% |
| 外部事实分流 | 20 | 只查 memory | 正确分流率 | ≥80% |

### 9.2 为什么假阳性重要

如果系统过度敏感，就会频繁输出：

```text
这个不能确定。
这个缺少依据。
这个需要确认。
```

这会损害可用性。

因此，负向约束不是越多越好，而是要在“拦截错误”和“不过度误杀”之间取得平衡。

---

## 10. 与现有系统的关系

TAM 不替代现有 memory framework。它更适合作为一层 adapter / middleware：

```text
底层：
向量库 / BM25 / Mem0 / LangMem / Zep / SQLite / JSON Store

中间层：
TAM Schema
Write Gate
Negative Constraint Index
Structured Rerank
Faithfulness Gate

上层：
个人助手
项目 Agent
企业知识 Agent
客户交付 Agent
多 Agent 工作流
```

可以把 TAM 理解为：

```text
Agent 记忆系统的语义边界层。
```

---

## 11. 适用场景

### 11.1 个人长期 AI 助手

防止助手乱贴标签、乱推断用户身份、误用敏感信息。

### 11.2 项目型 Agent

保留项目状态、约束、决策和排除项，防止旧版本方案污染当前任务。

### 11.3 Handoff / Skill 沉淀

判断哪些内容值得沉淀为长期记忆或可复用工作流，哪些只是临时上下文。

### 11.4 企业 Agent

控制客户信息、内部政策、员工判断和公司事实之间的边界，减少乱承诺和乱引用。

---

## 12. 非适用场景

TAM 不适合用于：

1. 一次性短对话；
2. 纯创作任务；
3. 不需要长期记忆的工具型调用；
4. 通用百科问答；
5. 对延迟极度敏感、且低风险的场景。

---

## 13. 开放问题

1. `excluded_inferences` 应该由人工写入、规则生成，还是 LLM 辅助生成？
2. 如何控制负向约束的数量，避免系统过度保守？
3. 如何衡量负向约束的召回质量？
4. 如何在多 Agent 场景中分配记忆读写权限？
5. AI 推断类记忆是否应该默认进入隔离区？
6. 是否需要为敏感信息建立独立记忆库？
7. 负向约束是否可以从中文公考言语理解题库中半自动构建评估集？
8. 如何让用户查看并编辑“系统不能如何推断我”？

---

## 14. 结论

长期 Agent 记忆系统的核心问题，不只是“能不能记住”，而是：

```text
记住以后，能不能用得对？
```

本文提出的 TAM 不是新的大模型，也不是替代 RAG 的新检索方法。它更像是 Agent 记忆系统上的一层可信控制机制：

```text
写入前减少污染，
检索时保留边界，
生成前注入禁止推断，
生成后检查忠实性，
评估时量化误杀和漏检。
```

本文最核心的观点是：

> Agent 记忆不应该只保存“可以记住什么”，还应该保存“不能从这条记忆推出什么”。

这就是负向记忆的意义。

如果长期 Agent 要成为个人、项目和企业工作流的一部分，那么记忆系统必须从“相似召回”升级为“可约束、可回溯、可审计”的可信记忆系统。

---

## 15. 建议引用格式

```bibtex
@misc{tian2026tam,
  title  = {Negative Memory: Making Excluded Inferences First-Class Citizens in Agent Memory Systems},
  author = {Tian, Yishu},
  year   = {2026},
  note   = {RFC Draft v0.1, Trustworthy Agent Memory}
}
```
