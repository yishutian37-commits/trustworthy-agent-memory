"""Lightweight TAM v0.3 memory package."""

from .agent import (
    AgentDraftAction,
    AgentDraftCheck,
    AgentMemoryConfig,
    AgentMemoryRuntime,
    AgentTurn,
)
from .adapters import TAMAutoGenMemory, TAMLangChainMiddleware
from .extractor import RuleBasedExtractor
from .api import TamMemoryHTTPServer, build_api_server, run_api_server
from .embeddings import CachedEmbeddingProvider, OpenAICompatibleEmbeddingClient
from .external import (
    ExternalEvidence,
    ExternalFactProvider,
    ExternalFactRouter,
    FactRoute,
    FactRouteDecision,
)
from .faithfulness import (
    ClaimCheck,
    FaithfulnessConfig,
    FaithfulnessResult,
    FaithfulnessVerdict,
    LLMFaithfulnessGate,
    RubricError,
    RuleBasedFaithfulnessGate,
)
from .factory import build_tam_service
from .gate import CompositeWriteGate, GateDecision, LLMWriteGateReviewer, RuleBasedWriteGate
from .llm import LLMExtractorAdapter, LLMProviderError, OpenAICompatibleJSONClient
from .maintainer import MaintainerReport, MemoryMaintainer
from .evaluation import (
    EvaluationCategory,
    EvaluationOutcome,
    EvaluationReport,
    EvaluationRunner,
    EvaluationSample,
    build_mvp_evaluation_samples,
    load_evaluation_samples_jsonl,
    write_evaluation_outcomes_jsonl,
    write_evaluation_samples_jsonl,
    write_tam_failures_jsonl,
)
from .models import (
    ClaimType,
    ExcludedInference,
    MemoryItem,
    RawEvent,
    RiskLevel,
    SensitivityCategory,
    SensitivityPolicyAction,
    SourceType,
    Status,
)
from .retrieval import (
    EmbeddingProvider,
    MemoryContext,
    RetrievalConfig,
    RetrievalDebugTrace,
    RetrievalEngine,
    RetrievalFilter,
)
from .sensitivity import (
    SensitiveInfoClassifier,
    SensitivityDetection,
    SensitivityPolicy,
    apply_sensitivity_policy,
    policy_for_category,
    redact_sensitive_text,
)
from .service import TamMemoryService
from .storage import SQLiteMemoryStore

__all__ = [
    "AgentDraftAction",
    "AgentDraftCheck",
    "AgentMemoryConfig",
    "AgentMemoryRuntime",
    "AgentTurn",
    "TAMAutoGenMemory",
    "TAMLangChainMiddleware",
    "ClaimType",
    "ClaimCheck",
    "CachedEmbeddingProvider",
    "EvaluationCategory",
    "EvaluationOutcome",
    "EvaluationReport",
    "EvaluationRunner",
    "EvaluationSample",
    "ExternalEvidence",
    "ExternalFactProvider",
    "ExternalFactRouter",
    "ExcludedInference",
    "EmbeddingProvider",
    "FaithfulnessConfig",
    "FaithfulnessResult",
    "FaithfulnessVerdict",
    "FactRoute",
    "FactRouteDecision",
    "GateDecision",
    "LLMExtractorAdapter",
    "LLMFaithfulnessGate",
    "LLMProviderError",
    "LLMWriteGateReviewer",
    "MemoryContext",
    "MemoryItem",
    "MaintainerReport",
    "MemoryMaintainer",
    "OpenAICompatibleJSONClient",
    "OpenAICompatibleEmbeddingClient",
    "RawEvent",
    "RetrievalConfig",
    "RetrievalDebugTrace",
    "RetrievalEngine",
    "RetrievalFilter",
    "RiskLevel",
    "RuleBasedExtractor",
    "RuleBasedFaithfulnessGate",
    "RuleBasedWriteGate",
    "RubricError",
    "SensitiveInfoClassifier",
    "SensitivityCategory",
    "SensitivityDetection",
    "SensitivityPolicy",
    "SensitivityPolicyAction",
    "CompositeWriteGate",
    "SQLiteMemoryStore",
    "SourceType",
    "Status",
    "TamMemoryService",
    "TamMemoryHTTPServer",
    "apply_sensitivity_policy",
    "build_mvp_evaluation_samples",
    "build_tam_service",
    "build_api_server",
    "load_evaluation_samples_jsonl",
    "run_api_server",
    "policy_for_category",
    "redact_sensitive_text",
    "write_evaluation_outcomes_jsonl",
    "write_evaluation_samples_jsonl",
    "write_tam_failures_jsonl",
]
