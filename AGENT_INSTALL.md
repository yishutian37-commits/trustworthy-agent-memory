# Agent Install Guide

This file is written for an autonomous agent that receives this repository and
needs to decide whether to install it, how to verify it, and how to integrate it.

## What This Project Is

`tam-memory` is a local trustworthy memory layer for agents. It stores explicit
user-provided memory, retrieves relevant memory context before generation, and
checks draft answers against remembered constraints before returning them.

Use it when the host agent needs durable memory for user preferences, project
state, negative constraints, or safety-sensitive "do not infer this" behavior.

Do not use it as a general web knowledge base or a replacement for short-term
conversation history.

## Install Decision

Install this project if all are true:

- Python 3.10 or newer is available.
- The host agent can either import a Python package or call a local HTTP API.
- The host agent needs persistent user/project memory, not just the current chat
  transcript.

Prefer in-process integration when the host agent is Python. Prefer HTTP only
when the host agent is not Python or needs process isolation.

## Installation

From the repository root:

```bash
python -m pip install -e .
```

For a non-editable install:

```bash
python -m pip install .
```

The core runtime has no third-party runtime dependencies.

If pip cannot write to its default cache directory, disable pip cache:

```bash
python -m pip install --no-cache-dir -e .
```

On Windows PowerShell:

```powershell
python -m pip install --no-cache-dir -e .
```

In a heavily sandboxed environment, an agent can verify installability without
writing to the Python environment:

```bash
python -m pip install --no-cache-dir --target .agent-install-test .
PYTHONPATH=.agent-install-test python -c "import tam_memory; print(tam_memory.AgentMemoryRuntime.__name__)"
```

## Verification

Run the quick health check first:

```bash
python scripts/agent_healthcheck.py
```

Expected result: JSON with `"ok": true`.

Then run the full local test suite:

```bash
python -m unittest discover -s tests
```

Run the built-in evaluation gate:

```bash
python -m tam_memory eval --fail-on-threshold
```

The provider smoke tests are skipped by default. They should only be enabled
after real provider credentials are configured.

## Recommended In-Process Integration

```python
from tam_memory import AgentMemoryRuntime, TamMemoryService

service = TamMemoryService("tam-memory.db")
memory = AgentMemoryRuntime(service)

turn = memory.start_turn(
    user_message,
    system_prompt=system_prompt,
    history=history,
)
draft_answer = model_call(turn.messages)
final_answer = memory.guard_or_raise(turn, draft_answer)
```

Use `turn.messages` as the model input. It contains the original system prompt,
the retrieved TAM memory block, prior history, and the new user message.

`guard_or_raise` returns the draft answer when safe. If the draft violates a
remembered negative constraint, it returns a conservative fallback response.

## Framework Adapters

LangChain / LangGraph style middleware:

```python
from tam_memory import AgentMemoryRuntime, TAMLangChainMiddleware, TamMemoryService

runtime = AgentMemoryRuntime(TamMemoryService("tam-memory.db"))
middleware = TAMLangChainMiddleware(runtime)

state_update = middleware.before_model({"messages": messages})
model_state = model_call(state_update["messages"])
guarded_update = middleware.after_model({**state_update, "messages": model_state["messages"]})
```

AutoGen style memory adapter:

```python
from tam_memory import AgentMemoryRuntime, TAMAutoGenMemory, TamMemoryService

runtime = AgentMemoryRuntime(TamMemoryService("tam-memory.db"))
memory = TAMAutoGenMemory(runtime)

await memory.add("Remember: this project must stay local-first.")
await memory.update_context(model_context)
```

Both adapters are optional and duck-typed; this package does not import those
frameworks at module import time.

## Fact Routing

Before using memory for a query, an agent can ask TAM whether the query should
use user memory, external facts, both, or neither:

```bash
tam-memory --db tam-memory.db route "combine my preference with today's price"
```

The possible routes are `memory_only`, `external_required`, `mixed`, and
`no_memory_needed`.

External facts are represented as `ExternalEvidence` and cached with TTL. They
should not be written as long-term user memory.

## HTTP Integration

Start the local API:

```bash
tam-memory --db tam-memory.db --api-token change-me serve --host 127.0.0.1 --port 8765
```

Send `Authorization: Bearer change-me` to all non-health endpoints.

For a production Agent runtime, enable the LLM-backed extractor, reviewer,
Faithfulness Gate, and optional embedding retrieval:

```bash
export TAM_API_TOKEN="change-me"
export TAM_LLM_BASE_URL="https://api.openai.com/v1"
export TAM_LLM_API_KEY="..."
export TAM_LLM_MODEL="..."
export TAM_EMBEDDING_BASE_URL="https://api.openai.com/v1"
export TAM_EMBEDDING_API_KEY="..."
export TAM_EMBEDDING_MODEL="..."

tam-memory --db tam-memory.db \
  --llm-extractor \
  --llm-reviewer \
  --llm-faithfulness \
  --enable-embeddings \
  serve --host 127.0.0.1 --port 8765
```

Systemd examples are available in `deploy/systemd/`.

Useful endpoints:

- `GET /health`
- `POST /ingest`
- `POST /retrieve`
- `POST /check`
- `POST /forget`
- `POST /maintain`

## Optional Provider Wiring

The default implementation is deterministic and offline. To use real
OpenAI-compatible providers:

```bash
export TAM_LLM_BASE_URL="https://api.openai.com/v1"
export TAM_LLM_API_KEY="..."
export TAM_LLM_MODEL="..."
export TAM_EMBEDDING_BASE_URL="https://api.openai.com/v1"
export TAM_EMBEDDING_API_KEY="..."
export TAM_EMBEDDING_MODEL="..."
```

Run real provider smoke tests only when credentials are intentionally available:

```bash
export TAM_RUN_PROVIDER_SMOKE=1
python -m unittest discover -s tests
```

## Operational Notes

- SQLite is the default storage backend.
- Raw events are the source of truth.
- Memory writes require valid source references.
- Sensitive memories are quarantined by default.
- `/health` is public; all other HTTP endpoints require a bearer token when
  `TAM_API_TOKEN` or `--api-token` is configured.
