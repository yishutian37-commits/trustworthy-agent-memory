from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import TamMemoryService


def main() -> None:
    service = TamMemoryService()
    try:
        event, decisions = service.ingest_user_turn(
            "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量、买断制。"
        )
        print(f"RawEvent: {event.id}")
        for decision in decisions:
            print(f"Accepted: {decision.accepted}")
            print(f"Warnings: {decision.warnings}")
            if decision.memory:
                print(f"Memory: {decision.memory.main_claim}")

        context = service.retrieve_context("GEO Agent 方案里能不能用飞书做核心协作平台？")
        print("\n--- Prompt Context ---")
        print(context.prompt_block())
    finally:
        service.close()


if __name__ == "__main__":
    main()

