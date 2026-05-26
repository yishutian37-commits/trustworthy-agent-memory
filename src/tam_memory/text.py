from __future__ import annotations

import re


TOKEN_RE = re.compile(r"[A-Za-z0-9_+\-./]+|[\u4e00-\u9fff]")
SENSITIVE_TERMS = {
    "身份证",
    "银行卡",
    "密码",
    "收入",
    "负债",
    "病",
    "药",
    "痛风",
    "诉讼",
    "medical",
    "legal",
    "finance",
    "password",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def lexical_score(query: str, document: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    document_tokens = set(tokenize(document))
    if not document_tokens:
        return 0.0
    overlap = query_tokens & document_tokens
    return len(overlap) / len(query_tokens)


def contains_sensitive_terms(text: str) -> bool:
    lower = normalize_text(text)
    return any(term.lower() in lower for term in SENSITIVE_TERMS)
