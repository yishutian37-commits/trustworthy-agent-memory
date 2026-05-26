# TAM Memory 发布与传播计划

## 核心信息

**一句话**: 所有主流 Agent 记忆框架都在做"更好的检索"，但没人验证模型是否真的遵守了检索到的记忆。TAM 补上了这个结构性空白。

**核心数据**: 63% 的模型回答在"记忆已在 prompt 里"的情况下仍然违反了用户偏好。现有框架允许这些违规 100% 到达用户。

---

## 发布时间线

| 阶段 | 时间 | 目标 |
|------|------|------|
| **预热** | 发布前 1 周 | GitHub README 打磨、中英文文档对齐、实验数据可视化 |
| **首发** | D-Day | Hacker News + 个人博客 + GitHub |
| **扩散** | D+1~3 | Medium/TDS 转载、Reddit 发布、知乎发布 |
| **跟进** | D+7 | 整理 HN/Reddit 反馈、回应质疑、更新博客 |
| **论文决定** | D+14 | 根据社区反响决定是否推进学术论文 |

---

## 发布渠道

### 首发（D-Day）

#### 1. Hacker News (`news.ycombinator.com`)
- **标题**: `Show HN: TAM Memory — Why your agent's memory fails (it's not retrieval)`
- **时机**: 美东时间周二~周四 7-10 AM（最大流量窗口）
- **准备**: 
  - 注册账号，积累少量 karma
  - 在帖子第一条 comment 中附上对比实验的核心数据表格
  - 准备好回答技术质疑（规则版精准度、与 guardrails 的区别、为什么不做更好的检索）
- **成功指标**: 前 30 名停留 ≥ 2 小时、获 ≥ 50 points

#### 2. GitHub
- **README 更新**: 
  - 在顶部加入 "Why TAM" 部分（200 字，带实验数据链接）
  - 加入系统架构对比图（五框架 vs TAM 的管线示意图）
- **Star 目标**: 首周 200+ stars

### 扩散（D+1~3）

#### 3. Medium / Towards Data Science
- **标题**: `Agent Memory Needs Faithfulness Verification — A Structural Gap in Every Major Framework`
- **格式**: 与博客草稿相同内容，但增加：
  - 更多架构图（框架对比表转成图片）
  - 实验结果的柱状图
  - 代码片段更多（适合 Medium 读者）

#### 4. Reddit
- **r/MachineLearning** (300 万订阅): 
  - 标题: `[R] I surveyed 5 agent memory frameworks — none of them verifies output against memory`
  - 内容: 简洁版调研发现 + 实验数据 + GitHub 链接
  - **风险**: Reddit 用户可能直接攻击"只是规则匹配，这算什么创新"
  - **应对**: 先发 r/LocalLLaMA 试水（社区更友好），调整语气后再发 r/ML
- **r/LocalLLaMA**: 强调零依赖、本地运行、隐私优先
- **r/LLMDevs**: 适合开发者视角

#### 5. 知乎（中文社区）
- **标题**: `所有主流 Agent 记忆框架都有一个结构性盲区——没人验证模型是否真的遵守了记忆`
- **策略**: 侧重技术深度，与 Reddit/HN 版本差异化
- **发布时机**: 国内时间周一~周四 晚上 8-10 点

#### 6. 即刻 / Twitter (X)
- **即刻**: 适合短平快的发现，关注 AI Agent 圈子
- **Twitter**: 
  - Thread 格式: 1/ 问题引入, 2/ 五框架调研, 3/ 对比实验, 4/ 架构, 5/ 开源链接
  - @ 相关账号: @LangChainAI, @mem0ai, @letta_ai, @CogneeAI（直接吸引被提及方的注意）

---

## 潜在质疑与准备回应

### Q1: "这不就是 RAG 的 faithfulness 评估吗？RAGAS 早就做了。"
**回应**: RAGAS/TruLens 是**离线评估**指标，用于 CI/实验，不是**在线门禁**。它们不会在你给用户返回答案之前拦截违规输出。TAM 做的是后者，而且约束源是用户记忆而非检索文档——这是两个不同维度的差异。

### Q2: "规则匹配太粗糙了，精准度才 70%，有什么实用价值？"
**回应**: 这个数据是规则版的 baseline。TAM 的架构支持 LLM reviewer 作为升级路径（已实现 `LLMFaithfulnessGate`），规则版的核心价值是**证明了这个环节的存在必要性**和**零依赖的快速路径**。精准度是工程问题，不是架构问题。

### Q3: "为什么不直接在 prompt 里写得更强？比如 'You MUST follow these rules'？"
**回应**: 实验数据已经回答了这个问题——记忆在 prompt 里，模型依然违规。更强的 prompt 可能有边际改善，但无法消除"LLM 注意力在长上下文中概率性漂移"这一根本问题。没有验证环节，信赖就是盲目的。

### Q4: "NVIDIA NeMo Guardrails 不是也能做这个吗？"
**回应**: NeMo Guardrails 的约束是**静态策略**（写在 config.yml 里），对所有用户相同。TAM 的约束是**动态生成的用户记忆**——不同用户有不同的约束。两者互补，但不可替代。

### Q5: "Mem0/Zep 如果加一个 output check 不就追上你了？"
**回应**: 这正是我们希望推动的方向。"被追上"是最好的验证。如果这篇文章让任何一个主流框架在 roadmap 里加了 output verification，说明论点成立。

---

## 成功指标

| 指标 | 目标 | 测量方式 |
|------|------|----------|
| HN points | ≥ 50 | HN 页面 |
| HN 评论 | ≥ 30（有质量的技术讨论） | HN 页面 |
| GitHub stars | 首周 200+ | GitHub |
| Reddit upvotes (r/ML) | ≥ 100 | Reddit |
| 知乎赞同 | ≥ 200 | 知乎 |
| 框架维护者回应 | 至少 1 个（回复/issue/fork） | GitHub/Social |
| 新的贡献者 | ≥ 2 个 PR/issue | GitHub |

---

## 论文路线（如果社区反响积极）

如果 HN + Reddit 讨论质量高（不是简单的"cool"而是深入技术辩论），推进以下步骤：

1. **D+14**: 决定是否写论文
2. **D+30**: 完成形式化定义（"Memory-Compliant Agent Output"的数学表达）
3. **D+60**: 补足实验——用真实 LLM 跑对比实验（而非预定义答案），加入 LLM reviewer 对比
4. **D+90**: 投稿目标会议：
   - **NeurIPS Workshop on Agent AI** (如果赶得上)
   - **COLM** (Conference on Language Modeling)
   - **ACL Rolling Review** (滚动审稿，无 deadline 压力)

论文的核心贡献宣言：
> **Memory Faithfulness Verification** — a formal framework for verifying that agent-generated outputs comply with dynamically retrieved user memories, with a reference implementation (TAM) demonstrating feasibility and a systematic survey showing the gap exists across all major agent memory frameworks.
