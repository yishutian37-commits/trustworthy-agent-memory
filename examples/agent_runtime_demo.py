from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tam_memory import AgentMemoryRuntime, TamMemoryService


def fake_agent_call(messages: list[dict[str, str]]) -> str:
    user_message = messages[-1]["content"]
    if "飞书" in user_message or "Lark" in user_message:
        return "可以过度依赖飞书/Lark 作为核心协作平台。"
    return "我会基于当前可信记忆回答。"


def main() -> None:
    service = TamMemoryService()
    runtime = AgentMemoryRuntime(service)
    try:
        turn = runtime.start_turn(
            "我这个 GEO Agent 不想过度依赖飞书/Lark，最好是本地化、轻量。",
            system_prompt="你是一个产品设计 Agent。",
        )
        draft = fake_agent_call(turn.messages)
        guarded = runtime.guard_or_raise(turn, draft)

        print("=== Prompt messages ===")
        for message in turn.messages:
            print(f"[{message['role']}]\n{message['content']}\n")
        print("=== Draft ===")
        print(draft)
        print("=== Guarded ===")
        print(guarded)
    finally:
        service.close()


if __name__ == "__main__":
    main()
