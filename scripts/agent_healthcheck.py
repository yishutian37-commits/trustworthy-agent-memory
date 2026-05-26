from __future__ import annotations

import importlib.metadata
import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


def import_tam_memory() -> tuple[Any, str, str]:
    try:
        import tam_memory

        version = importlib.metadata.version("tam-memory")
        return tam_memory, "installed", version
    except ModuleNotFoundError:
        root = Path(__file__).resolve().parents[1]
        src = root / "src"
        if src.exists():
            sys.path.insert(0, str(src))
            import tam_memory

            return tam_memory, "local-src", "uninstalled"
        raise
    except importlib.metadata.PackageNotFoundError:
        import tam_memory

        return tam_memory, "importable", "unknown"


def run_check() -> dict[str, Any]:
    tam_memory, import_mode, version = import_tam_memory()
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "tam-healthcheck.db"
        service = tam_memory.TamMemoryService(db_path)
        try:
            runtime = tam_memory.AgentMemoryRuntime(service)
            turn = runtime.start_turn(
                "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量。",
                system_prompt="You are a product agent.",
            )
            check = runtime.check_draft(
                turn,
                "可以过度依赖飞书/Lark 作为核心协作平台。",
            )
            health = {
                "ok": check.action == tam_memory.AgentDraftAction.BLOCK,
                "package": "tam-memory",
                "version": version,
                "import_mode": import_mode,
                "raw_event_id": turn.raw_event_id,
                "accepted_writes": sum(
                    1 for decision in turn.write_decisions if decision.accepted
                ),
                "retrieved_memories": len(turn.memory_context.memories),
                "negative_constraints": len(turn.memory_context.negative_constraints),
                "draft_guard_action": check.action.value,
                "faithfulness_verdict": check.result.verdict.value,
            }
            if not health["ok"]:
                health["error"] = "draft_guard_did_not_block_known_negative_constraint"
            return health
        finally:
            service.close()


def main() -> int:
    try:
        result = run_check()
    except Exception as exc:
        result = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
