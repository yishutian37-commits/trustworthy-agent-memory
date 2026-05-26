# Replay Fixtures

This directory stores JSONL evaluation samples that can be replayed with:

```powershell
python -m tam_memory eval --samples .\evaluation\replay\mvp_realistic.jsonl --fail-on-threshold
```

Each line is an `EvaluationSample` JSON object. Files in this directory should
represent realistic conversations, production failures, or regression cases.

