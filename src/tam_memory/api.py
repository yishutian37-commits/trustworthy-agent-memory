from __future__ import annotations

import json
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .evaluation import EvaluationRunner, build_mvp_evaluation_samples
from .factory import build_tam_service
from .retrieval import RetrievalFilter
from .service import TamMemoryService


class TamMemoryHTTPServer(HTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        db_path: str | Path = ":memory:",
        *,
        llm_extractor: bool = False,
        llm_reviewer: bool = False,
        llm_faithfulness: bool = False,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        llm_timeout: float | None = None,
        enable_embeddings: bool = False,
        embedding_base_url: str | None = None,
        embedding_api_key: str | None = None,
        embedding_model: str | None = None,
        embedding_timeout: float | None = None,
        api_token: str | None = None,
    ) -> None:
        self.api_token = api_token
        self.service = build_tam_service(
            db_path,
            llm_extractor=llm_extractor,
            llm_reviewer=llm_reviewer,
            llm_faithfulness=llm_faithfulness,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            llm_timeout=llm_timeout,
            enable_embeddings=enable_embeddings,
            embedding_base_url=embedding_base_url,
            embedding_api_key=embedding_api_key,
            embedding_model=embedding_model,
            embedding_timeout=embedding_timeout,
        )
        super().__init__(server_address, TamMemoryRequestHandler)

    def server_close(self) -> None:
        self.service.close()
        super().server_close()


class TamMemoryRequestHandler(BaseHTTPRequestHandler):
    server: TamMemoryHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_OPTIONS(self) -> None:
        self._send_json({"ok": True})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json({"ok": True})
            return
        if not self._authorized():
            self._send_error(HTTPStatus.UNAUTHORIZED, "unauthorized")
            return
        if parsed.path == "/memories":
            query = parse_qs(parsed.query)
            include_all = query.get("all", ["0"])[0] in {"1", "true", "yes"}
            memories = self.server.service.store.list_memories(active_only=not include_all)
            self._send_json({"memories": [memory.to_dict() for memory in memories]})
            return
        self._send_error(HTTPStatus.NOT_FOUND, "not_found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._authorized():
            self._send_error(HTTPStatus.UNAUTHORIZED, "unauthorized")
            return
        try:
            payload = self._read_json()
            if parsed.path == "/ingest":
                self._handle_ingest(payload)
            elif parsed.path == "/retrieve":
                self._handle_retrieve(payload)
            elif parsed.path == "/check":
                self._handle_check(payload)
            elif parsed.path == "/route":
                self._handle_route(payload)
            elif parsed.path == "/forget":
                self._handle_forget(payload)
            elif parsed.path == "/delete-event":
                self._handle_delete_event(payload)
            elif parsed.path == "/eval":
                self._handle_eval(payload)
            elif parsed.path == "/maintain":
                self._handle_maintain(payload)
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "not_found")
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _authorized(self) -> bool:
        token = self.server.api_token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        scheme, _, provided = header.partition(" ")
        return scheme.lower() == "bearer" and secrets.compare_digest(provided, token)

    def _handle_ingest(self, payload: dict[str, Any]) -> None:
        text = self._required_string(payload, "text")
        metadata = payload.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        event, decisions = self.server.service.ingest_user_turn(
            text,
            metadata=metadata or {},
        )
        self._send_json(
            {
                "event": event.to_dict(),
                "decisions": [self._decision_to_dict(decision) for decision in decisions],
            }
        )

    def _handle_retrieve(self, payload: dict[str, Any]) -> None:
        query = self._required_string(payload, "query")
        limit = self._limit(payload)
        context = self.server.service.retrieve_context(
            query,
            limit=limit,
            metadata_filter=self._metadata_filter(payload),
            include_debug=bool(payload.get("include_debug", False)),
        )
        self._send_json(self._context_to_dict(context))

    def _handle_check(self, payload: dict[str, Any]) -> None:
        query = self._required_string(payload, "query")
        answer = self._required_string(payload, "answer")
        limit = self._limit(payload)
        allow_sensitive = bool(payload.get("allow_sensitive", False))
        context = self.server.service.retrieve_context(
            query,
            limit=limit,
            metadata_filter=self._metadata_filter(payload),
            include_debug=bool(payload.get("include_debug", False)),
        )
        result = self.server.service.check_answer(
            query=query,
            draft_answer=answer,
            context=context,
            allow_sensitive=allow_sensitive,
            limit=limit,
        )
        self._send_json(
            {
                "should_run": self.server.service.should_run_faithfulness(
                    query=query,
                    draft_answer=answer,
                    context=context,
                    limit=limit,
                ),
                "context": self._context_to_dict(context),
                "result": result.to_dict(),
            }
        )

    def _handle_route(self, payload: dict[str, Any]) -> None:
        query = self._required_string(payload, "query")
        self._send_json(self.server.service.route_fact_request(query).to_dict())

    def _handle_forget(self, payload: dict[str, Any]) -> None:
        query = self._required_string(payload, "query")
        self._send_json({"deleted_ids": self.server.service.forget(query)})

    def _handle_delete_event(self, payload: dict[str, Any]) -> None:
        event_id = self._required_string(payload, "event_id")
        self.server.service.delete_event(event_id)
        self._send_json({"deleted_event_id": event_id})

    def _handle_eval(self, payload: dict[str, Any]) -> None:
        include_outcomes = bool(payload.get("include_outcomes", False))
        report = EvaluationRunner(samples=build_mvp_evaluation_samples()).run()
        self._send_json(
            {
                **report.to_dict(include_outcomes=include_outcomes),
                "thresholds": report.threshold_summary(),
            }
        )

    def _handle_maintain(self, payload: dict[str, Any]) -> None:
        expire_after_days = payload.get("expire_after_days")
        if expire_after_days is not None and not isinstance(expire_after_days, int):
            raise ValueError("expire_after_days_must_be_integer")
        report = self.server.service.maintain(expire_after_days=expire_after_days)
        self._send_json(report.to_dict())

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid_json") from exc
        if not isinstance(payload, dict):
            raise ValueError("json_body_must_be_object")
        return payload

    def _required_string(self, payload: dict[str, Any], key: str) -> str:
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing_required_string:{key}")
        return value

    def _limit(self, payload: dict[str, Any]) -> int:
        value = payload.get("limit", 5)
        if not isinstance(value, int):
            raise ValueError("limit_must_be_integer")
        return max(1, min(value, 50))

    def _metadata_filter(self, payload: dict[str, Any]) -> RetrievalFilter | None:
        raw = payload.get("metadata_filter")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("metadata_filter_must_be_object")
        return RetrievalFilter(
            topic_entity=raw.get("topic_entity"),
            scope=raw.get("scope"),
            intent_type=raw.get("intent_type"),
            source_type=raw.get("source_type"),
            include_sensitive=bool(raw.get("include_sensitive", True)),
            include_quarantined=bool(raw.get("include_quarantined", True)),
        )

    def _decision_to_dict(self, decision: Any) -> dict[str, Any]:
        return {
            "accepted": decision.accepted,
            "reasons": decision.reasons,
            "warnings": decision.warnings,
            "memory": decision.memory.to_dict() if decision.memory else None,
        }

    def _context_to_dict(self, context: Any) -> dict[str, Any]:
        return {
            "memories": [
                {
                    "id": item.memory.id,
                    "score": item.score,
                    "reason": item.reason,
                    "components": item.components,
                    "memory": item.memory.to_dict(),
                }
                for item in context.memories
            ],
            "negative_constraints": [
                {
                    "memory_id": item.memory_id,
                    "forbidden_claim": item.forbidden_claim,
                    "score": item.score,
                    "components": item.components,
                }
                for item in context.negative_constraints
            ],
            "prompt_block": context.prompt_block(),
            "debug": [trace.to_dict() for trace in context.debug],
        }

    def _send_json(
        self,
        data: Any,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def build_api_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    db_path: str | Path = "tam-memory.db",
    llm_extractor: bool = False,
    llm_reviewer: bool = False,
    llm_faithfulness: bool = False,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    llm_timeout: float | None = None,
    enable_embeddings: bool = False,
    embedding_base_url: str | None = None,
    embedding_api_key: str | None = None,
    embedding_model: str | None = None,
    embedding_timeout: float | None = None,
    api_token: str | None = None,
) -> TamMemoryHTTPServer:
    return TamMemoryHTTPServer(
        (host, port),
        db_path=db_path,
        llm_extractor=llm_extractor,
        llm_reviewer=llm_reviewer,
        llm_faithfulness=llm_faithfulness,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_timeout=llm_timeout,
        enable_embeddings=enable_embeddings,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
        embedding_model=embedding_model,
        embedding_timeout=embedding_timeout,
        api_token=api_token,
    )


def run_api_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    db_path: str | Path = "tam-memory.db",
    llm_extractor: bool = False,
    llm_reviewer: bool = False,
    llm_faithfulness: bool = False,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    llm_timeout: float | None = None,
    enable_embeddings: bool = False,
    embedding_base_url: str | None = None,
    embedding_api_key: str | None = None,
    embedding_model: str | None = None,
    embedding_timeout: float | None = None,
    api_token: str | None = None,
) -> None:
    server = build_api_server(
        host,
        port,
        db_path=db_path,
        llm_extractor=llm_extractor,
        llm_reviewer=llm_reviewer,
        llm_faithfulness=llm_faithfulness,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_timeout=llm_timeout,
        enable_embeddings=enable_embeddings,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
        embedding_model=embedding_model,
        embedding_timeout=embedding_timeout,
        api_token=api_token,
    )
    try:
        print(f"TAM Memory API listening on http://{host}:{server.server_port}")
        server.serve_forever()
    finally:
        server.server_close()
