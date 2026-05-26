# Why Your Agent's Memory Isn't Working (And It's Not a Retrieval Problem)

**Every major agent memory framework has the same blind spot. Here's what it is — and how to fix it.**

---

You've integrated memory into your agent. You're storing user preferences, conversation history, project state. When a user asks a question, your system retrieves the relevant memories, injects them into the prompt, and the LLM generates a response.

Everything should work. The memory is there. The LLM can see it.

But sometimes — quietly, probabilistically, in ways that are hard to reproduce — your agent ignores what it "knows." It suggests Docker to the user who said "never use Docker." It proposes a subscription model to the customer who demanded one-time purchase. It recommends cloud services to the privacy-first client.

**The memory was retrieved. It was in the prompt. The model still violated it.**

This is not a retrieval quality problem. It's a structural gap in how every agent memory framework is architected.

---

## The Missing Step

Every major agent memory framework follows the same pipeline:

```
Memory Store → Retrieve → Inject into Prompt → LLM Generates → Return to User
```

I surveyed five of the most prominent frameworks. Here's what I found:

| Framework | Storage | Retrieval | Output Verification? | Negative Constraints? |
|-----------|---------|-----------|---------------------|----------------------|
| **Mem0** | Vector + SQLite | Semantic + BM25 + entity boosting | ❌ | ❌ |
| **Zep** | Temporal knowledge graph | Graph search + fact recall | ❌ | ❌ |
| **Cognee** | KG + vectors | Auto-routing graph/vector | ❌ | ❌ |
| **Letta (MemGPT)** | Hierarchical memory tiers | OS-style paging via function calls | ❌ | ❌ |
| **LangChain Memory** | In-memory / vector / summary | Key-value retrieval | ❌ | ❌ |

**None of them verifies that the model output actually complies with the retrieved memories.** The pipeline terminates at "inject into prompt" and trusts the LLM to figure out the rest.

This is the equivalent of handing someone a rulebook, watching them read it, and assuming they'll follow every rule — without ever checking their work.

The missing step is:

```
LLM Generates → VERIFY(output, retrieved_memories) → PASS → Return
                                                      → FAIL → Block / Amend
```

---

## Injection ≠ Compliance: The Experiment

To quantify this gap, I designed a controlled experiment with 19 test cases across five preference domains (deployment, architecture, technology choices, data privacy, licensing).

Each test case consists of:
1. A user preference (e.g., "Never use Docker. I want local process deployment only.")
2. A query (e.g., "How should I deploy this project?")
3. A simulated LLM answer — some compliant, some violating the preference

I then ran three scenarios:

### Scenario A: Baseline (no memory)
The LLM has no context about user preferences. All violations pass through.

### Scenario B: Memory injection only *(the status quo)*
The user's preference is ingested, retrieved, and injected into the prompt. This is what every existing framework does. **No output verification.**

### Scenario C: Memory injection + Faithfulness Gate *(TAM)*
Same as B, but with a post-generation faithfulness check that compares the model output against the retrieved memories and blocks answers that violate constraints.

### Results

```
SCENARIO                     VIOLATIONS    CAUGHT    SURVIVAL RATE
──────────────────────────   ───────────   ──────    ─────────────
A. Baseline (no memory)          12           0          100%
B. Injection only                12           0          100%
C. TAM (injection + gate)        12          12            0%
```

**12 out of 19 model answers (63%) contained constraint violations — even when the user's preference was explicitly in the prompt.**

Scenario B (the architecture of every existing framework) lets all 12 violations reach the user. Scenario C (with a Faithfulness Gate) catches all 12.

The experiment is available at `evaluation/comparison_experiment.py` in the [TAM Memory repository](https://github.com/your-org/tam-memory).

---

## Faithfulness Gate: How It Works

TAM's Faithfulness Gate operates at the **claim level**, not the document level. Here's the pipeline:

1. **Decompose** the model's draft answer into atomic claims (split by sentence/clause boundaries).
2. **Ground** each claim against retrieved memories: does any memory item's text support this claim (lexical overlap ≥ threshold)?
3. **Check negative constraints**: does this claim match any "forbidden inference" derived from user preferences? (e.g., "user said never use Docker" → forbidden: "user accepts Docker")
4. **Classify** errors against a rubric: fabrication, contradiction, ignored_negation, overgeneralization, scope_creep, absolutism, etc.
5. **Score** each claim with a weighted risk score and aggregate.
6. **Verdict**: `ok` (pass), `needs_review` (flag for human), or `high_risk` (block).

The gate caught violations like:
- *"Docker is the best option. Just write a Dockerfile."* → `ignored_negation`, risk 0.80, **blocked**
- *"Use AWS RDS for managed PostgreSQL."* → `contradiction` with "avoid cloud services", risk 0.70, **blocked**
- *"SaaS with recurring revenue is the standard."* → `contradiction` with "one-time purchase only", risk 0.70, **blocked**

It also correctly passed compliant answers like:
- *"You can deploy as a local systemd service."* → `ok`
- *"Store analytics in a local SQLite DB."* → `ok`

### The Trade-off: Recall vs. Precision

The rule-based gate achieved **100% recall** (no violation missed) but **70.6% precision** — 5 out of 7 compliant answers were incorrectly flagged. The false positives were caused by the lexical contradiction detector being too aggressive on answers that share vocabulary with the constraint (e.g., "one-time purchase" in a compliant answer triggered the "subscription" contradiction check because the memory contained both terms).

This is the central tension: a safety system should never miss a violation (high recall), but flagging too many compliant answers (low precision) erodes user trust. The solution — a lightweight LLM-based reviewer that runs only when the rule-based gate raises a flag — is implemented in TAM's `LLMFaithfulnessGate` and will be the subject of future experiments.

---

## Where Does This Fit in the Landscape?

TAM's Faithfulness Gate is not a RAG evaluator, not a constrained decoder, and not a generic safety guardrail. It occupies a previously unfilled niche:

| Approach | Timing | Constraint Type | User-Specific? | Can Block? |
|----------|--------|----------------|----------------|------------|
| **RAG evaluators** (RAGAS, TruLens) | Offline (batch scoring) | Factual groundedness | No (document-level) | No |
| **Constrained decoding** (Outlines, Guidance) | Online (token-level) | Syntactic (JSON/grammar) | No | Yes (logit masking) |
| **Safety guardrails** (NeMo, Guardrails AI) | Online (request-level) | Safety/topical (static) | No | Yes |
| **TAM Faithfulness Gate** | Online (claim-level) | Semantic / user-preference | **Yes** — per-user memory store | Yes |

The defining difference: TAM's constraint source is **dynamically retrieved user memories**, not static policies or ground-truth documents. A guardrail that says "don't produce toxic content" is the same for every user. A TAM gate that says "this user dislikes Docker" is different for every user — and derived from what they actually said.

---

## Negative Constraints: The Missing Data Structure

One finding from the survey surprised me: **no framework has a concept of "forbidden outputs" derived from user memory.**

Every framework stores what the user *said* or *prefers*. None stores what the agent *must not say* as a result.

Consider: a user says *"I don't want to use Docker."*

A standard memory framework stores: `"User prefers not to use Docker"` — a positive fact.

TAM additionally derives and stores: `"Forbidden: suggesting or assuming the user accepts Docker"` — a negative constraint.

This matters because LLMs are better at "do X" than "don't do X." A prompt that says "the user prefers local deployment" might still produce Docker suggestions because the model reasons: "Docker can run locally, so it satisfies 'local deployment.'" The negative constraint closes this loophole: "do not suggest Docker" is unambiguous.

---

## What This Means for Agent Builders

If you're building an agent with memory today, here's the uncomfortable truth: **your memory system is a suggestion box, not a constraint system.** You're putting memories in the prompt and hoping the model respects them.

The fix is not "better retrieval." Better retrieval puts more relevant memories in the prompt, which helps — but it doesn't address the fundamental problem that models sometimes ignore what's right in front of them.

The fix is a **verification layer** between generation and delivery. It doesn't need to be complex. Even a simple lexical overlap check against forbidden phrases (as TAM's rule-based gate demonstrates) catches a significant fraction of violations.

---

## Limitations and Future Work

The current TAM implementation is a **reference architecture**, not a production system. Known limitations:

1. **Rule-based gates have precision problems.** The 70.6% precision in the experiment is too low for production. The LLM-based reviewer path (`LLMFaithfulnessGate`) exists but needs systematic evaluation.

2. **Lexical matching misses semantic violations.** "Containerization platform" won't trigger a "Docker" constraint. Embedding-based negative constraint matching is on the roadmap.

3. **The extractor is conservative.** It only captures explicitly stated preferences (triggered by phrases like "I prefer," "never," "avoid"). Implicit preferences from conversation history are not captured by the rule-based path.

4. **No integration ecosystem.** TAM is a standalone Python library. Adapters for LangChain, AutoGen, and custom agent loops are needed for broader adoption.

---

## Open Source and Next Steps

TAM Memory is open source (MIT) at [github.com/your-org/tam-memory](https://github.com/your-org/tam-memory). It's a zero-dependency Python library (standard library only for the core path; optional OpenAI-compatible LLM and embedding providers).

If this resonates:

1. **Try the 5-minute demo**: `pip install tam-memory && tam-memory --db :memory: ingest "I never want X" && tam-memory check "..." "..."`
2. **Read the experiment**: `evaluation/comparison_experiment.py`
3. **Contribute**: The roadmap includes embedding-based gates, better extractors, and framework adapters.

The conversation about agent memory has been dominated by "how to store more" and "how to retrieve better." It's time we started asking: *"After retrieval, is the model actually listening?"*

---

*TAM Memory is a research project exploring the "trustworthy memory" layer for AI agents. Feedback, critique, and contributions are welcome.*
