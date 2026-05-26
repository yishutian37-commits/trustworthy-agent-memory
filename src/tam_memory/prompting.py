from __future__ import annotations

from importlib import resources
from typing import Any


class PromptValidationError(ValueError):
    pass


def load_prompt(name: str) -> str:
    filename = f"{name}.md" if not name.endswith(".md") else name
    return (
        resources.files("tam_memory.prompts")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )


def validate_extractor_response(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise PromptValidationError("extractor_response_not_object")
    memories = response.get("memories")
    if not isinstance(memories, list):
        raise PromptValidationError("extractor_memories_not_list")
    for row in memories:
        if not isinstance(row, dict):
            raise PromptValidationError("extractor_memory_not_object")
        if not isinstance(row.get("main_claim"), str) or not row["main_claim"].strip():
            raise PromptValidationError("extractor_memory_missing_main_claim")
    return response


def validate_reviewer_response(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise PromptValidationError("reviewer_response_not_object")
    if "accepted" not in response:
        raise PromptValidationError("reviewer_missing_accepted")
    if not isinstance(response.get("accepted"), bool):
        raise PromptValidationError("reviewer_accepted_not_bool")
    for key in ("reasons", "warnings"):
        if key in response and not isinstance(response[key], list):
            raise PromptValidationError(f"reviewer_{key}_not_list")
    if "patch" in response and not isinstance(response["patch"], dict):
        raise PromptValidationError("reviewer_patch_not_object")
    return response


def validate_faithfulness_response(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise PromptValidationError("faithfulness_response_not_object")
    if not isinstance(response.get("claims"), list):
        raise PromptValidationError("faithfulness_claims_not_list")
    if response.get("verdict") not in {"ok", "needs_review", "high_risk"}:
        raise PromptValidationError("faithfulness_invalid_verdict")
    try:
        float(response.get("risk_score"))
    except (TypeError, ValueError) as exc:
        raise PromptValidationError("faithfulness_invalid_risk_score") from exc
    for row in response["claims"]:
        if not isinstance(row, dict):
            raise PromptValidationError("faithfulness_claim_not_object")
        if not isinstance(row.get("claim"), str) or not row["claim"].strip():
            raise PromptValidationError("faithfulness_claim_missing_text")
    return response
