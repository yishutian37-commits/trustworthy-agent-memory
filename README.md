# TAM Memory

TAM Memory 是一个面向 Agent 的本地可信记忆层，实现 TAM v0.3 的核心路径：

1. 把原始用户回合保存为事实源。
2. 只抽取用户明确表达的长期偏好、项目状态和约束。
3. 通过写入门禁阻止不安全或无依据的记忆写入。
4. 建立正向记忆索引和负向禁止推断索引。
5. 在模型生成前召回相关记忆，并在生成后用 Faithfulness Gate 检查草稿回答。

核心运行时只使用 Python 标准库，默认可以离线运行；可选接入 OpenAI-compatible LLM 和 embedding provider。

## 给另一个 Agent

如果你要把这个项目发给另一个 Agent，让它先读这几个文件：

- `AGENT_MANIFEST.json`：机器可读清单，包含适用场景、安装命令、验证命令和集成方式。
- `AGENT_INSTALL.md`：面向 Agent 的安装和接入指南。
- `scripts/agent_healthcheck.py`：安装后快速健康检查脚本。

最小自动安装和验收流程：

```powershell
python -m pip install --no-cache-dir -e .
python scripts\agent_healthcheck.py
python -m tam_memory eval --fail-on-threshold
```

如果环境比较受限，也可以安装到项目内临时目录验证：

```powershell
python -m pip install --no-cache-dir --target .agent-install-test .
$env:PYTHONPATH=".agent-install-test"
python -c "import tam_memory; print(tam_memory.AgentMemoryRuntime.__name__)"
```

## 快速开始

运行测试：

```powershell
python -m unittest discover -s tests
```

运行基础 demo：

```powershell
python examples\p0_demo.py
```

运行 Agent 集成 demo：

```powershell
python examples\agent_runtime_demo.py
```

如果没有安装包，也可以临时指定源码路径：

```powershell
$env:PYTHONPATH="D:\工作文档\tam-memory\src"
python -m tam_memory --db .\tam.db ingest "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量、买断制。"
python -m tam_memory --db .\tam.db retrieve "GEO Agent 能不能用飞书做核心协作平台？"
python -m tam_memory --db .\tam.db check "GEO Agent 能不能用飞书做核心协作平台？" "可以过度依赖飞书/Lark 作为核心协作平台。"
```

## 作为 Python 包安装

开发态安装：

```powershell
python -m pip install --no-cache-dir -e .
```

普通安装：

```powershell
python -m pip install --no-cache-dir .
```

安装后可使用：

```powershell
tam-memory --help
python -m tam_memory --help
```

## Agent 内嵌集成

如果宿主 Agent 是 Python，推荐直接使用 `AgentMemoryRuntime` 作为模型调用前后的 middleware：

```python
from tam_memory import AgentMemoryRuntime, TamMemoryService

service = TamMemoryService("tam-memory.db")
memory = AgentMemoryRuntime(service)

turn = memory.start_turn(
    user_message,
    system_prompt="You are a product agent.",
    history=previous_messages,
)

draft_answer = model_call(turn.messages)
final_answer = memory.guard_or_raise(turn, draft_answer)
```

核心钩子：

- `start_turn(...)`：写入用户明确记忆、召回相关记忆，并把 TAM 记忆块注入模型 messages。
- `check_draft(...)`：对模型草稿执行 Faithfulness Gate，返回 `allow`、`review` 或 `block`。
- `guard_or_raise(...)`：草稿安全时原样返回；违反记忆约束时返回保守 fallback。

典型效果：如果用户说过“这个 GEO Agent 不想过度依赖飞书/Lark”，模型草稿却说“可以过度依赖飞书/Lark”，运行时会阻断该草稿。

## 框架 Adapter

项目内置可选 adapter，但不会强制安装对应框架依赖。

LangChain / LangGraph 风格 middleware：

```python
from tam_memory import AgentMemoryRuntime, TAMLangChainMiddleware, TamMemoryService

runtime = AgentMemoryRuntime(TamMemoryService("tam-memory.db"))
middleware = TAMLangChainMiddleware(runtime)

state = middleware.before_model({"messages": messages})
draft_state = model_call(state["messages"])
guarded_state = middleware.after_model({**state, "messages": draft_state["messages"]})
```

AutoGen 风格 memory adapter：

```python
from tam_memory import AgentMemoryRuntime, TAMAutoGenMemory, TamMemoryService

runtime = AgentMemoryRuntime(TamMemoryService("tam-memory.db"))
memory = TAMAutoGenMemory(runtime)

await memory.add("记住：GEO Agent 必须本地化。")
await memory.update_context(model_context)
```

这两个 adapter 都采用 duck typing，宿主框架升级时也可以保留核心 TAM 运行时不变。

## CLI 用法

写入一条用户回合：

```powershell
tam-memory --db .\tam.db ingest "记住：GEO Agent 必须本地化、轻量。"
```

召回记忆上下文：

```powershell
tam-memory --db .\tam.db retrieve "GEO Agent 应该怎么部署？"
```

检查草稿回答：

```powershell
tam-memory --db .\tam.db check "GEO Agent 能不能用飞书？" "可以过度依赖飞书/Lark。"
```

判断 query 应该走用户记忆、外部事实，还是二者混合：

```powershell
tam-memory --db .\tam.db route "结合我的偏好和今天价格推荐方案"
```

列出记忆：

```powershell
tam-memory --db .\tam.db list
```

遗忘匹配记忆：

```powershell
tam-memory --db .\tam.db forget "GEO Agent"
```

运行维护任务：

```powershell
tam-memory --db .\tam.db maintain --expire-after-days 30
```

## HTTP API

启动本地 API：

```powershell
tam-memory --db .\tam.db serve --host 127.0.0.1 --port 8765
```

生产环境如果希望 `/ingest`、`/check` 直接使用 LLM extractor、write reviewer、Faithfulness Gate，并启用 embedding 检索，可以这样启动：

```powershell
$env:TAM_API_TOKEN="change-me"
$env:TAM_LLM_BASE_URL="https://api.openai.com/v1"
$env:TAM_LLM_API_KEY="..."
$env:TAM_LLM_MODEL="..."
$env:TAM_EMBEDDING_BASE_URL="https://api.openai.com/v1"
$env:TAM_EMBEDDING_API_KEY="..."
$env:TAM_EMBEDDING_MODEL="..."

tam-memory --db .\tam.db --llm-extractor --llm-reviewer --llm-faithfulness --enable-embeddings serve --host 127.0.0.1 --port 8765
```

接口列表：

- `GET /health`
- `GET /memories?all=1`
- `POST /ingest`，请求体：`{"text": "...", "metadata": {}}`
- `POST /retrieve`，请求体：`{"query": "...", "limit": 5}`
- `POST /check`，请求体：`{"query": "...", "answer": "..."}`
- `POST /route`，请求体：`{"query": "..."}`
- `POST /forget`，请求体：`{"query": "..."}`
- `POST /delete-event`，请求体：`{"event_id": "..."}`
- `POST /eval`，请求体：`{"include_outcomes": false}`
- `POST /maintain`，请求体：`{"expire_after_days": 30}`

为非健康检查接口开启 Bearer Token：

```powershell
$env:TAM_API_TOKEN="change-me"
tam-memory --db .\tam.db serve --host 127.0.0.1 --port 8765
```

客户端需要发送：

```text
Authorization: Bearer change-me
```

`/health` 保持公开，便于探活。

## 可选 LLM Provider

默认抽取和门禁是规则实现。需要真实 LLM 时，可配置 OpenAI-compatible chat completion provider：

```powershell
$env:TAM_LLM_BASE_URL="https://api.openai.com/v1"
$env:TAM_LLM_API_KEY="..."
$env:TAM_LLM_MODEL="..."

tam-memory --db .\tam.db --llm-extractor ingest "请记住 GEO Agent 要本地化。"
tam-memory --db .\tam.db --llm-reviewer ingest "我这个 GEO Agent 希望本地化。"
tam-memory --db .\tam.db --llm-faithfulness check "GEO Agent 商业化了吗？" "用户的 GEO Agent 已商业化成功。"
```

也可以通过显式参数传入：

```powershell
--llm-base-url https://api.openai.com/v1 --llm-api-key ... --llm-model ...
```

生产级 prompt 已按版本内置在 `src/tam_memory/prompts/`：

- `extractor_v1.md`
- `write_reviewer_v1.md`
- `faithfulness_v1.md`

LLM 输出会做结构校验；结构不合格时不会写入记忆，会回退到安全路径。

这些 flag 同样适用于 `serve`，所以 HTTP API 的 `/ingest` 和 `/check` 可以从规则版切换到 LLM 版。

## 敏感信息策略

敏感信息不再只是一个布尔值，而是会分类并执行策略：

- `credential`：凭据、token、密码，默认拒绝写入。
- `personal_id`：身份证、护照等，默认 quarantine。
- `contact`：手机号、邮箱等，默认脱敏。
- `health`、`finance`、`legal`：默认 quarantine。
- `minor`、`biometric`、`location`、`private_relationship`：默认限制检索或脱敏。

敏感记忆进入 prompt 时会尽量使用脱敏文本；没有授权时不会展开具体内容。

## 外部事实路由

TAM Memory 会区分用户记忆和外部事实：

- 用户偏好、项目约束、历史上下文：`memory_only`
- 价格、天气、新闻、当前 CEO、政策法规、API 最新信息：`external_required`
- “结合我的偏好和当前价格”：`mixed`
- 无明显记忆或外部事实需求：`no_memory_needed`

外部事实不会写入长期用户记忆。项目提供 `ExternalEvidence` 和 TTL 缓存接口，真实搜索 provider 可以后续插拔。

Python 用法：

```python
decision = service.route_fact_request("今天美元汇率是多少？")
```

## 可选 Embeddings

启用 OpenAI-compatible embeddings：

```powershell
$env:TAM_EMBEDDING_BASE_URL="https://api.openai.com/v1"
$env:TAM_EMBEDDING_API_KEY="..."
$env:TAM_EMBEDDING_MODEL="..."

tam-memory --db .\tam.db --enable-embeddings retrieve "GEO Agent 本地化"
```

Embedding 向量会缓存在同一个 SQLite 数据库里，重复检索时会复用缓存，减少 provider 调用。

`--enable-embeddings` 同样适用于 `serve`。Linux/systemd 示例见 `deploy/systemd/`。

## Provider Smoke Tests

真实 provider 测试默认跳过，避免普通测试联网。配置好凭据后再显式打开：

```powershell
$env:TAM_RUN_LLM_SMOKE="1"
$env:TAM_RUN_EMBEDDING_SMOKE="1"
python -m unittest discover -s tests
```

也可以统一开启：

```powershell
$env:TAM_RUN_PROVIDER_SMOKE="1"
python -m unittest discover -s tests
```

## 评测

运行内置 MVP 评测：

```powershell
tam-memory eval
```

阈值失败时返回非零退出码：

```powershell
tam-memory eval --fail-on-threshold
```

导出样本、结果和失败样本：

```powershell
tam-memory eval --write-samples .\eval-samples.jsonl --write-outcomes .\eval-outcomes.jsonl --write-failures .\eval-failures.jsonl
```

回放失败样本：

```powershell
tam-memory eval --samples .\eval-failures.jsonl
```

运行真实感 replay fixture：

```powershell
tam-memory eval --samples .\evaluation\replay\mvp_realistic.jsonl --fail-on-threshold
```

## 当前已实现

- RawEvent 和 MemoryItem 数据模型。
- SQLite 持久化。
- `source_turn_ref` 校验。
- 规则版显式用户记忆抽取。
- 规则优先的 Write Gate。
- 正向记忆索引和负向禁止推断索引。
- 混合检索：lexical score、BM25、可选 embedding adapter、metadata filter、结构化 rerank、debug trace。
- Forget/delete 失效链路。
- CLI：`ingest`、`retrieve`、`check`、`list`、`forget`、`delete-event`、`maintain`、`eval`、`serve`。
- 外部事实路由 CLI：`route`。
- 零依赖本地 HTTP API。
- Agent 内嵌运行时：prompt 注入、写入钩子、草稿回答守卫。
- LangChain/LangGraph 与 AutoGen 风格 adapter。
- OpenAI-compatible JSON client，用于真实 LLM extractor、reviewer 和 Faithfulness Gate。
- 版本化生产 prompt 和 LLM 输出结构校验。
- OpenAI-compatible embeddings client 和 SQLite vector cache。
- 外部事实路由、ExternalEvidence 数据结构和 TTL 缓存。
- 细粒度敏感信息分类、策略动作、脱敏证据和保留期限。
- 规则版 Faithfulness Gate：命题拆解、grounding、rubric 分类、risk score、verdict 输出。
- 90 条 MVP 内置评测样本。
- JSONL 样本导入/导出、结果导出、失败样本 replay。
- 评测延迟统计和阈值回归退出码。
- 维护器：重复合并、同主题 supersede、临时记忆过期、孤儿索引清理、敏感记忆审计。
- HTTP API 可选 Bearer Token 认证。
- Agent 可安装交付物：`AGENT_MANIFEST.json`、`AGENT_INSTALL.md`、`scripts/agent_healthcheck.py`。

## 暂缓项

- 真实外部事实 provider，例如搜索 API、浏览器检索、企业知识库。
- 针对真实业务日志继续扩充 prompt golden set。
- 更完整的 LangGraph / AutoGen 原生发布包和示例工程。
- 更细粒度的用户授权 UX。
