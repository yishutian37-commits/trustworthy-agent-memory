from __future__ import annotations

import argparse
import json
import os
from typing import Any

from .api import run_api_server
from .evaluation import (
    EvaluationRunner,
    build_mvp_evaluation_samples,
    load_evaluation_samples_jsonl,
    write_evaluation_outcomes_jsonl,
    write_evaluation_samples_jsonl,
    write_tam_failures_jsonl,
)
from .factory import build_tam_service
from .retrieval import RetrievalFilter
from .service import TamMemoryService


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 2
    return int(args.handler(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tam-memory")
    parser.add_argument("--db", default="tam-memory.db", help="SQLite database path")
    parser.add_argument(
        "--llm-extractor",
        action="store_true",
        help="Use the configured LLM provider for memory extraction",
    )
    parser.add_argument(
        "--llm-reviewer",
        action="store_true",
        help="Use the configured LLM provider for adversarial write review",
    )
    parser.add_argument(
        "--llm-faithfulness",
        action="store_true",
        help="Use the configured LLM provider for Faithfulness Gate checks",
    )
    parser.add_argument("--llm-base-url", help="OpenAI-compatible base URL")
    parser.add_argument("--llm-api-key", help="OpenAI-compatible API key")
    parser.add_argument("--llm-model", help="OpenAI-compatible model name")
    parser.add_argument("--llm-timeout", type=float, help="LLM request timeout seconds")
    parser.add_argument(
        "--enable-embeddings",
        action="store_true",
        help="Use the configured embedding provider during retrieval",
    )
    parser.add_argument("--embedding-base-url", help="OpenAI-compatible embeddings base URL")
    parser.add_argument("--embedding-api-key", help="OpenAI-compatible embeddings API key")
    parser.add_argument("--embedding-model", help="OpenAI-compatible embeddings model name")
    parser.add_argument(
        "--embedding-timeout",
        type=float,
        help="Embedding request timeout seconds",
    )
    parser.add_argument(
        "--api-token",
        default=os.getenv("TAM_API_TOKEN"),
        help="Bearer token required by the local HTTP API server",
    )
    subcommands = parser.add_subparsers(dest="command")

    ingest = subcommands.add_parser("ingest", help="Ingest one user turn")
    ingest.add_argument("text")
    ingest.set_defaults(handler=handle_ingest)

    retrieve = subcommands.add_parser("retrieve", help="Retrieve memory context")
    retrieve.add_argument("query")
    retrieve.add_argument("--limit", type=int, default=5)
    retrieve.add_argument("--topic")
    retrieve.add_argument("--scope")
    retrieve.add_argument("--intent-type")
    retrieve.add_argument("--source-type")
    retrieve.add_argument("--exclude-sensitive", action="store_true")
    retrieve.add_argument("--exclude-quarantined", action="store_true")
    retrieve.add_argument("--include-debug", action="store_true")
    retrieve.set_defaults(handler=handle_retrieve)

    route = subcommands.add_parser(
        "route",
        help="Decide whether a query should use memory, external facts, or both",
    )
    route.add_argument("query")
    route.set_defaults(handler=handle_route)

    check = subcommands.add_parser("check", help="Run Faithfulness Gate on an answer")
    check.add_argument("query")
    check.add_argument("answer")
    check.add_argument("--allow-sensitive", action="store_true")
    check.add_argument("--limit", type=int, default=5)
    check.set_defaults(handler=handle_check)

    eval_cmd = subcommands.add_parser("eval", help="Run the built-in MVP evaluation")
    eval_cmd.add_argument(
        "--include-outcomes",
        action="store_true",
        help="Include every sample outcome in the JSON output",
    )
    eval_cmd.add_argument("--samples", help="Read evaluation samples from JSONL")
    eval_cmd.add_argument("--write-samples", help="Write the sample set to JSONL")
    eval_cmd.add_argument("--write-outcomes", help="Write all outcomes to JSONL")
    eval_cmd.add_argument("--write-failures", help="Write TAM failures to JSONL")
    eval_cmd.add_argument(
        "--fail-on-threshold",
        action="store_true",
        help="Exit with code 1 if any PRD threshold fails",
    )
    eval_cmd.set_defaults(handler=handle_eval)

    maintain = subcommands.add_parser("maintain", help="Run background memory maintenance")
    maintain.add_argument("--expire-after-days", type=int)
    maintain.set_defaults(handler=handle_maintain)

    serve = subcommands.add_parser("serve", help="Start the local HTTP API server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(handler=handle_serve)

    list_cmd = subcommands.add_parser("list", help="List memories")
    list_cmd.add_argument("--all", action="store_true", help="Include inactive memories")
    list_cmd.set_defaults(handler=handle_list)

    forget = subcommands.add_parser("forget", help="Mark matching memories as deleted")
    forget.add_argument("query")
    forget.set_defaults(handler=handle_forget)

    delete_event = subcommands.add_parser(
        "delete-event", help="Soft-delete a raw event and invalidate linked memories"
    )
    delete_event.add_argument("event_id")
    delete_event.set_defaults(handler=handle_delete_event)

    return parser


def handle_ingest(args: argparse.Namespace) -> int:
    with_service(args, lambda service: _handle_ingest(service, args.text))
    return 0


def handle_retrieve(args: argparse.Namespace) -> int:
    with_service(
        args,
        lambda service: _handle_retrieve(
            service,
            args.query,
            args.limit,
            retrieval_filter_from_args(args),
            args.include_debug,
        ),
    )
    return 0


def handle_list(args: argparse.Namespace) -> int:
    with_service(args, lambda service: _handle_list(service, include_all=args.all))
    return 0


def handle_check(args: argparse.Namespace) -> int:
    with_service(
        args,
        lambda service: _handle_check(
            service,
            query=args.query,
            answer=args.answer,
            allow_sensitive=args.allow_sensitive,
            limit=args.limit,
        ),
    )
    return 0


def handle_route(args: argparse.Namespace) -> int:
    with_service(
        args,
        lambda service: _print(service.route_fact_request(args.query).to_dict()),
    )
    return 0


def handle_forget(args: argparse.Namespace) -> int:
    with_service(args, lambda service: _print({"deleted_ids": service.forget(args.query)}))
    return 0


def handle_eval(args: argparse.Namespace) -> int:
    samples = (
        load_evaluation_samples_jsonl(args.samples)
        if args.samples
        else build_mvp_evaluation_samples()
    )
    if args.write_samples:
        write_evaluation_samples_jsonl(samples, args.write_samples)
    report = EvaluationRunner(samples=samples).run()
    if args.write_outcomes:
        write_evaluation_outcomes_jsonl(report.outcomes, args.write_outcomes)
    if args.write_failures:
        write_tam_failures_jsonl(report, args.write_failures)
    _print(
        {
            **report.to_dict(include_outcomes=args.include_outcomes),
            "thresholds": report.threshold_summary(),
        }
    )
    if args.fail_on_threshold and not report.all_thresholds_passed():
        return 1
    return 0


def handle_delete_event(args: argparse.Namespace) -> int:
    def action(service: TamMemoryService) -> None:
        service.delete_event(args.event_id)
        _print({"deleted_event_id": args.event_id})

    with_service(args, action)
    return 0


def handle_maintain(args: argparse.Namespace) -> int:
    with_service(
        args,
        lambda service: _print(
            service.maintain(expire_after_days=args.expire_after_days).to_dict()
        ),
    )
    return 0


def handle_serve(args: argparse.Namespace) -> int:
    run_api_server(
        args.host,
        args.port,
        db_path=args.db,
        llm_extractor=args.llm_extractor,
        llm_reviewer=args.llm_reviewer,
        llm_faithfulness=args.llm_faithfulness,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        llm_model=args.llm_model,
        llm_timeout=args.llm_timeout,
        enable_embeddings=args.enable_embeddings,
        embedding_base_url=args.embedding_base_url,
        embedding_api_key=args.embedding_api_key,
        embedding_model=args.embedding_model,
        embedding_timeout=args.embedding_timeout,
        api_token=args.api_token,
    )
    return 0


def with_service(args: argparse.Namespace, action: Any) -> None:
    service = build_tam_service(
        args.db,
        llm_extractor=args.llm_extractor,
        llm_reviewer=args.llm_reviewer,
        llm_faithfulness=args.llm_faithfulness,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        llm_model=args.llm_model,
        llm_timeout=args.llm_timeout,
        enable_embeddings=args.enable_embeddings,
        embedding_base_url=args.embedding_base_url,
        embedding_api_key=args.embedding_api_key,
        embedding_model=args.embedding_model,
        embedding_timeout=args.embedding_timeout,
    )
    try:
        action(service)
    finally:
        service.close()


def _handle_ingest(service: TamMemoryService, text: str) -> None:
    event, decisions = service.ingest_user_turn(text)
    _print(
        {
            "event": event.to_dict(),
            "decisions": [
                {
                    "accepted": decision.accepted,
                    "reasons": decision.reasons,
                    "warnings": decision.warnings,
                    "memory": decision.memory.to_dict() if decision.memory else None,
                }
                for decision in decisions
            ],
        }
    )


def retrieval_filter_from_args(args: argparse.Namespace) -> RetrievalFilter | None:
    if not any(
        [
            args.topic,
            args.scope,
            args.intent_type,
            args.source_type,
            args.exclude_sensitive,
            args.exclude_quarantined,
        ]
    ):
        return None
    return RetrievalFilter(
        topic_entity=args.topic,
        scope=args.scope,
        intent_type=args.intent_type,
        source_type=args.source_type,
        include_sensitive=not args.exclude_sensitive,
        include_quarantined=not args.exclude_quarantined,
    )


def _handle_retrieve(
    service: TamMemoryService,
    query: str,
    limit: int,
    metadata_filter: RetrievalFilter | None = None,
    include_debug: bool = False,
) -> None:
    context = service.retrieve_context(
        query,
        limit=limit,
        metadata_filter=metadata_filter,
        include_debug=include_debug,
    )
    _print(
        {
            "memories": [
                {
                    "id": item.memory.id,
                    "score": item.score,
                    "reason": item.reason,
                    "components": item.components,
                    "main_claim": item.memory.main_claim,
                    "topic_entity": item.memory.topic_entity,
                }
                for item in context.memories
            ],
            "negative_constraints": [
                {
                    "memory_id": item.memory_id,
                    "score": item.score,
                    "components": item.components,
                    "forbidden_claim": item.forbidden_claim,
                }
                for item in context.negative_constraints
            ],
            "prompt_block": context.prompt_block(),
            "debug": [trace.to_dict() for trace in context.debug],
        }
    )


def _handle_check(
    service: TamMemoryService,
    *,
    query: str,
    answer: str,
    allow_sensitive: bool,
    limit: int,
) -> None:
    context = service.retrieve_context(query, limit=limit)
    result = service.check_answer(
        query=query,
        draft_answer=answer,
        context=context,
        allow_sensitive=allow_sensitive,
        limit=limit,
    )
    _print(
        {
            "should_run": service.should_run_faithfulness(
                query=query,
                draft_answer=answer,
                context=context,
                limit=limit,
            ),
            "prompt_block": context.prompt_block(),
            "result": result.to_dict(),
        }
    )


def _handle_list(service: TamMemoryService, *, include_all: bool) -> None:
    memories = service.store.list_memories(active_only=not include_all)
    _print({"memories": [memory.to_dict() for memory in memories]})


def _print(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
