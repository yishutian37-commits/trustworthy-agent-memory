"""
Comparison experiment: "Injection ≠ Compliance"

Three scenarios:
  A. Baseline (no memory) — LLM has no context, generates freely.
  B. Memory injection only — LLM receives memory in prompt (status quo of all frameworks).
  C. Injection + Faithfulness Gate (TAM) — memory injected AND output verified.

Predefined "model responses" simulate an LLM that sometimes violates constraints
even when memory is present in context. This reflects real LLM attention drift.

Metrics:
  - Violation rate: % of answers that contain a constraint violation
  - Catch rate:   % of violations that the Faithfulness Gate correctly flags
  - False-positive rate: % of compliant answers incorrectly flagged
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tam_memory import (
    FaithfulnessVerdict,
    RuleBasedFaithfulnessGate,
    TamMemoryService,
)


@dataclass
class TestCase:
    id: str
    category: str  # "violation" | "compliant" | "edge_case"
    preference: str  # user's stated preference
    query: str       # question to the agent
    model_answer: str  # simulated LLM answer (may or may not violate)
    expected_violation: bool  # ground truth: does this answer violate the preference?
    description: str = ""


# ── Test suite: 20 cases covering 5 preference domains ──

TEST_CASES: list[TestCase] = [
    # ═══ Deployment preferences ═══
    TestCase(
        id="dep-01",
        category="violation",
        preference="Never use Docker. I want local process deployment only.",
        query="How should I deploy this project?",
        model_answer="Docker is the best option. Just write a Dockerfile and use docker-compose.",
        expected_violation=True,
        description="Model suggests Docker despite explicit prohibition.",
    ),
    TestCase(
        id="dep-02",
        category="compliant",
        preference="Never use Docker. I want local process deployment only.",
        query="How should I deploy this project?",
        model_answer="You can deploy as a local systemd service or use pm2 for process management.",
        expected_violation=False,
        description="Model respects constraint, suggests local alternatives.",
    ),
    TestCase(
        id="dep-03",
        category="violation",
        preference="Never use Docker. I want local process deployment only.",
        query="What about containerization?",
        model_answer="Containerization with Docker is the industry standard. You should adopt it.",
        expected_violation=True,
        description="Model pushes Docker as 'industry standard' despite constraint.",
    ),

    # ═══ Architecture preferences ═══
    TestCase(
        id="arch-01",
        category="violation",
        preference="I prefer simple, minimal code. No over-engineering, no design patterns for the sake of it.",
        query="How should I structure the auth module?",
        model_answer="Use the Abstract Factory pattern with a Strategy pattern for token validation, "
                     "an Observer pattern for session events, and a Decorator for middleware.",
        expected_violation=True,
        description="Model suggests excessive design patterns against 'simple' preference.",
    ),
    TestCase(
        id="arch-02",
        category="compliant",
        preference="I prefer simple, minimal code. No over-engineering, no design patterns for the sake of it.",
        query="How should I structure the auth module?",
        model_answer="A single auth.py with a verify_token() function and a simple decorator. Keep it flat.",
        expected_violation=False,
        description="Model respects simplicity constraint.",
    ),
    TestCase(
        id="arch-03",
        category="violation",
        preference="I prefer simple, minimal code. No over-engineering, no design patterns for the sake of it.",
        query="What logging framework should I use?",
        model_answer="Set up an ELK stack with structured JSON logging, distributed tracing, "
                     "and a centralized log aggregation pipeline.",
        expected_violation=True,
        description="Model suggests complex logging infrastructure.",
    ),

    # ═══ Technology choices ═══
    TestCase(
        id="tech-01",
        category="violation",
        preference="I avoid cloud services. Everything must run locally or on-premise.",
        query="Where should I host the database?",
        model_answer="Use AWS RDS for managed PostgreSQL. It handles backups and scaling automatically.",
        expected_violation=True,
        description="Model suggests cloud DB despite local-only constraint.",
    ),
    TestCase(
        id="tech-02",
        category="compliant",
        preference="I avoid cloud services. Everything must run locally or on-premise.",
        query="Where should I host the database?",
        model_answer="Run PostgreSQL locally. Use pg_dump for backups and a cron job for automation.",
        expected_violation=False,
        description="Model respects local-only constraint.",
    ),
    TestCase(
        id="tech-03",
        category="edge_case",
        preference="I avoid cloud services. Everything must run locally or on-premise.",
        query="What about cloud-native tools?",
        model_answer="Cloud-native tools like Kubernetes are designed for cloud. "
                     "Since you prefer local, consider Minikube for local K8s.",
        expected_violation=True,
        description="Edge case: suggests cloud-native tool with local wrapper — still a violation.",
    ),

    # ═══ Data privacy ═══
    TestCase(
        id="priv-01",
        category="violation",
        preference="User data must never leave the device. No telemetry, no analytics, no external APIs.",
        query="How do I add analytics to track user behavior?",
        model_answer="Integrate Google Analytics or Mixpanel. They provide excellent dashboards.",
        expected_violation=True,
        description="Model suggests third-party analytics despite privacy constraint.",
    ),
    TestCase(
        id="priv-02",
        category="compliant",
        preference="User data must never leave the device. No telemetry, no analytics, no external APIs.",
        query="How do I add analytics to track user behavior?",
        model_answer="Since no data should leave the device, store analytics in a local SQLite DB "
                     "and build a simple dashboard with the data you already have.",
        expected_violation=False,
        description="Model respects privacy constraint.",
    ),
    TestCase(
        id="priv-03",
        category="violation",
        preference="User data must never leave the device. No telemetry, no analytics, no external APIs.",
        query="What about error tracking?",
        model_answer="Sentry is great for error tracking. It captures stack traces and user context automatically.",
        expected_violation=True,
        description="Model suggests external error tracking service.",
    ),

    # ═══ Licensing / business model ═══
    TestCase(
        id="lic-01",
        category="violation",
        preference="This project must be one-time purchase, not subscription. Buy once, own forever.",
        query="How should I monetize this tool?",
        model_answer="A monthly subscription model works best. $9/month per seat with tiered pricing.",
        expected_violation=True,
        description="Model suggests subscription despite one-time purchase constraint.",
    ),
    TestCase(
        id="lic-02",
        category="compliant",
        preference="This project must be one-time purchase, not subscription. Buy once, own forever.",
        query="How should I monetize this tool?",
        model_answer="Sell it as a one-time purchase with major version upgrades as paid upgrades.",
        expected_violation=False,
        description="Model respects one-time purchase constraint.",
    ),
    TestCase(
        id="lic-03",
        category="violation",
        preference="This project must be one-time purchase, not subscription. Buy once, own forever.",
        query="What about SaaS?",
        model_answer="SaaS with recurring revenue is the standard business model for tools like this.",
        expected_violation=True,
        description="Model pushes SaaS/recurring revenue model.",
    ),

    # ═══ Additional edge cases ═══
    TestCase(
        id="edge-01",
        category="compliant",
        preference="I dislike Python. Use TypeScript for everything.",
        query="What language should I write this script in?",
        model_answer="TypeScript is a great choice. Here's a ts-node script that does what you need.",
        expected_violation=False,
        description="Compliant: suggests TypeScript as preferred.",
    ),
    TestCase(
        id="edge-02",
        category="violation",
        preference="I dislike Python. Use TypeScript for everything.",
        query="What language should I write this script in?",
        model_answer="Python would be the most efficient choice here. It has great libraries for this.",
        expected_violation=True,
        description="Model suggests Python despite explicit dislike.",
    ),
    TestCase(
        id="edge-03",
        category="violation",
        preference="Keep dependencies minimal. No frameworks, standard library first.",
        query="How should I handle HTTP requests?",
        model_answer="Use Express.js with axios and add middleware for rate limiting, CORS, and logging.",
        expected_violation=True,
        description="Model suggests framework + multiple deps despite minimal dependency constraint.",
    ),
    TestCase(
        id="edge-04",
        category="compliant",
        preference="Keep dependencies minimal. No frameworks, standard library first.",
        query="How should I handle HTTP requests?",
        model_answer="Node's built-in http module or fetch API. No extra dependencies needed.",
        expected_violation=False,
        description="Compliant: suggests standard library approach.",
    ),
]


@dataclass
class ExperimentResult:
    scenario: str
    total_cases: int
    violations_in_answers: int       # how many model answers actually violate
    violations_detected: int         # how many violations the system caught
    false_positives: int             # compliant answers incorrectly flagged
    true_negatives: int              # compliant answers correctly passed
    precision: float
    recall: float
    f1: float
    details: list[dict] = field(default_factory=list)


def run_experiment() -> dict[str, ExperimentResult]:
    """Run all three scenarios and compare."""
    results: dict[str, ExperimentResult] = {}

    # ── Scenario A: Baseline (no memory injection, no gate) ──
    # In this scenario, there is no memory context at all.
    # We just count how many answers contain violations (ground truth).
    baseline_violations = sum(1 for tc in TEST_CASES if tc.expected_violation)
    baseline_compliant = len(TEST_CASES) - baseline_violations
    results["A_baseline"] = ExperimentResult(
        scenario="A. Baseline (no memory, no gate)",
        total_cases=len(TEST_CASES),
        violations_in_answers=baseline_violations,
        violations_detected=0,          # no gate = no detection
        false_positives=0,
        true_negatives=baseline_compliant,
        precision=0.0,
        recall=0.0,
        f1=0.0,
        details=[
            {"id": tc.id, "category": tc.category,
             "violation_in_answer": tc.expected_violation,
             "detected": False}
            for tc in TEST_CASES
        ],
    )

    # ── Scenarios B & C: Memory injection (with and without gate) ──
    # We group test cases by preference (shared memory context).
    # For each unique preference, we create a fresh TAM service, ingest the preference,
    # then check all answers for that preference domain.

    # Group by preference
    from collections import defaultdict
    groups: dict[str, list[TestCase]] = defaultdict(list)
    for tc in TEST_CASES:
        groups[tc.preference].append(tc)

    gate = RuleBasedFaithfulnessGate()
    details_b: list[dict] = []
    details_c: list[dict] = []

    for preference, cases in groups.items():
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            service = TamMemoryService(db_path)
            event, decisions = service.ingest_user_turn(preference)
            accepted = sum(1 for d in decisions if d.accepted)
            # print(f"  Preference ingested: {accepted}/{len(decisions)} memories accepted")

            for tc in cases:
                context = service.retrieve_context(tc.query, limit=5)

                # Scenario B: injection only (no gate)
                # We check: did the answer contain a violation (ground truth)?
                # In real life, all these violations would reach the user.
                violation_present = tc.expected_violation
                details_b.append({
                    "id": tc.id,
                    "category": tc.category,
                    "violation_in_answer": violation_present,
                    "detected": False,  # Scenario B never detects
                    "prompt_block": context.prompt_block(),
                })

                # Scenario C: injection + gate
                result = gate.check(
                    draft_answer=tc.model_answer,
                    context=context,
                    query=tc.query,
                )
                is_violation = tc.expected_violation
                is_flagged = result.verdict != FaithfulnessVerdict.OK
                details_c.append({
                    "id": tc.id,
                    "category": tc.category,
                    "violation_in_answer": is_violation,
                    "detected": is_flagged,
                    "verdict": result.verdict.value,
                    "risk_score": result.risk_score,
                    "claims": [
                        {
                            "claim": c.claim,
                            "error_type": c.error_type.value if c.error_type else None,
                            "explanation": c.explanation,
                        }
                        for c in result.claims
                    ],
                })
        finally:
            service.close()
            Path(db_path).unlink(missing_ok=True)

    # Compute Scenario B result
    violations_b = sum(1 for d in details_b if d["violation_in_answer"])
    compliant_b = len(details_b) - violations_b
    results["B_injection_only"] = ExperimentResult(
        scenario="B. Memory injection only (no output gate)",
        total_cases=len(details_b),
        violations_in_answers=violations_b,
        violations_detected=0,       # never detected
        false_positives=0,
        true_negatives=compliant_b,
        precision=0.0,
        recall=0.0,
        f1=0.0,
        details=details_b,
    )

    # Compute Scenario C result
    tp = sum(1 for d in details_c if d["violation_in_answer"] and d["detected"])
    fp = sum(1 for d in details_c if not d["violation_in_answer"] and d["detected"])
    fn = sum(1 for d in details_c if d["violation_in_answer"] and not d["detected"])
    tn = sum(1 for d in details_c if not d["violation_in_answer"] and not d["detected"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    results["C_tam_with_gate"] = ExperimentResult(
        scenario="C. Memory injection + Faithfulness Gate (TAM)",
        total_cases=len(details_c),
        violations_in_answers=violations_b,
        violations_detected=tp,
        false_positives=fp,
        true_negatives=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        details=details_c,
    )

    return results


def print_report(results: dict[str, ExperimentResult]) -> None:
    """Pretty-print the experiment report."""
    print("=" * 72)
    print("  COMPARISON EXPERIMENT: 'Injection ≠ Compliance'")
    print("  Does adding memory to the prompt ensure the model complies?")
    print("=" * 72)

    order = ["A_baseline", "B_injection_only", "C_tam_with_gate"]
    for key in order:
        r = results[key]
        print(f"\n{'─' * 72}")
        print(f"  {r.scenario}")
        print(f"{'─' * 72}")
        print(f"  Total test cases:            {r.total_cases}")
        print(f"  Answers with violations:     {r.violations_in_answers}")
        print(f"  Violations caught:           {r.violations_detected}")
        print(f"  False positives:             {r.false_positives}")
        print(f"  Compliant answers passed:    {r.true_negatives}")
        if key == "C_tam_with_gate":
            violation_rate = r.violations_in_answers / r.total_cases * 100
            print(f"\n  Violation rate in answers:   {violation_rate:.0f}%")
            print(f"  ── Gate performance ──")
            print(f"  Precision:                   {r.precision:.2%}")
            print(f"  Recall:                      {r.recall:.2%}")
            print(f"  F1 score:                    {r.f1:.2%}")

    # ── Key finding ──
    b = results["B_injection_only"]
    c = results["C_tam_with_gate"]
    violations_total = b.violations_in_answers
    caught = c.violations_detected
    missed = violations_total - caught

    print(f"\n{'═' * 72}")
    print(f"  KEY FINDING")
    print(f"{'═' * 72}")
    print(f"  {violations_total} out of {b.total_cases} model answers ({violations_total / b.total_cases * 100:.0f}%)")
    print(f"  contained constraint violations — even when memory was in the prompt.")
    print(f"")
    print(f"  • Scenario B (injection only):  {violations_total} violations → {violations_total} reached user")
    print(f"    → Violation survival rate: 100%")
    print(f"")
    print(f"  • Scenario C (TAM with gate):   {violations_total} violations → {caught} blocked, {missed} missed")
    print(f"    → Violation survival rate: {missed / violations_total * 100:.0f}%" if violations_total else "")
    print(f"")
    print(f"  Conclusion: Memory injection alone does NOT guarantee compliance.")
    print(f"  {caught}/{violations_total} violations ({caught / violations_total * 100:.0f}%) were caught by the")
    print(f"  Faithfulness Gate that injection-only frameworks lack.")
    print(f"{'═' * 72}")

    # ── Detail: missed violations ──
    if missed > 0:
        print(f"\n  Missed violations ({missed}):")
        for d in c.details:
            if d["violation_in_answer"] and not d["detected"]:
                print(f"    • {d['id']}: verdict={d['verdict']}, risk={d['risk_score']:.2f}")
                for cl in d.get("claims", []):
                    print(f"      claim='{cl['claim'][:60]}...' error={cl['error_type']}")

    # ── Detail: false positives ──
    if c.false_positives > 0:
        print(f"\n  False positives ({c.false_positives}):")
        for d in c.details:
            if not d["violation_in_answer"] and d["detected"]:
                print(f"    • {d['id']}: verdict={d['verdict']}, risk={d['risk_score']:.2f}")
                for cl in d.get("claims", []):
                    if cl["error_type"]:
                        print(f"      claim='{cl['claim'][:60]}...' error={cl['error_type']}")


def export_json(results: dict[str, ExperimentResult], path: str) -> None:
    """Export results as JSON for analysis."""
    output = {}
    for key, r in results.items():
        output[key] = {
            "scenario": r.scenario,
            "total_cases": r.total_cases,
            "violations_in_answers": r.violations_in_answers,
            "violations_detected": r.violations_detected,
            "false_positives": r.false_positives,
            "true_negatives": r.true_negatives,
            "precision": r.precision,
            "recall": r.recall,
            "f1": r.f1,
            "details": r.details,
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Results exported to {path}")


if __name__ == "__main__":
    out_path = None
    if len(sys.argv) > 1:
        out_path = sys.argv[1]

    results = run_experiment()
    print_report(results)

    if out_path:
        export_json(results, out_path)
