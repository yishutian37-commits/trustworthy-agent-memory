# TAM v0.3 Implementation Plan

## P0 Done

- RawEvent and MemoryItem schema.
- SQLite Raw Event Store and Memory Store.
- Required `source_turn_ref` validation.
- Rule-based explicit user memory extractor.
- Rule-first Write Gate.
- Positive and negative indexes.
- Retrieval context with pre-generation negative constraints.
- Soft delete of RawEvent invalidates linked MemoryItem.
- Unit tests for the P0 end-to-end path.

## P1 Next

1. Add JSON API entrypoints for service integration.
2. Connect a concrete LLM provider to the extractor adapter.
3. Connect a concrete LLM provider to the adversarial Write Gate reviewer.
4. Expand conflict handling beyond same-topic supersede.
5. Add replay fixtures for failed extraction and gate cases.

## P2 Next

1. Add LLM-based claim decomposition as an optional adapter.
2. Ground claims against raw event excerpts, not only MemoryItem text.
3. Add replay fixtures for rubric classification failures.
4. Tune thresholds with the MVP evaluation set.
5. Add answer rewriting or downgrade strategy for `high_risk` results.

## P3 Evaluation

1. Add evaluation thresholds to CI once the project has a stable pipeline.
2. Expand D/E/F categories before v0.4: conflict, sensitive isolation, external fact routing.
3. Keep adding real failure samples to `evaluation/replay/*.jsonl`.

## Integration Hardening

1. Add production prompt fixtures for LLM extractor and reviewer.
2. Add external-fact routing and richer sensitive-information policies.

## Integration Hardening Done

- Added LangChain/LangGraph style middleware and AutoGen style memory adapter.
  Both are optional, duck-typed adapters, so the core package remains dependency
  free.
- Added fine-grained sensitive information policy: category detection,
  quarantine/reject/redact actions, retention hints, and redacted prompt output.
- Added versioned production prompt templates and LLM output validators for the
  extractor, write reviewer, and Faithfulness Gate.
- Added external fact routing (`memory_only`, `external_required`, `mixed`,
  `no_memory_needed`) plus `ExternalEvidence` and SQLite TTL cache primitives.
- Added agent-facing installability artifacts: `AGENT_MANIFEST.json`,
  `AGENT_INSTALL.md`, and `scripts/agent_healthcheck.py`. A receiving agent can
  now decide whether to install, install with `pip`, and verify the memory guard
  path without reading the full project history.
- Added in-process `AgentMemoryRuntime` for Agent integration. It wraps the
  agent loop with three hooks: `start_turn` for write/retrieve/prompt injection,
  `check_draft` for Faithfulness Gate review, and `guard_or_raise` for safe
  fallback responses.
- Added optional bearer-token auth for the local HTTP API. `/health` remains
  public for probes; all other endpoints require `Authorization: Bearer <token>`
  when `TAM_API_TOKEN` or `--api-token` is configured.
- Added provider-specific smoke tests behind explicit environment flags. Default
  test runs do not call external services; `TAM_RUN_LLM_SMOKE=1`,
  `TAM_RUN_EMBEDDING_SMOKE=1`, or `TAM_RUN_PROVIDER_SMOKE=1` enables real calls.
