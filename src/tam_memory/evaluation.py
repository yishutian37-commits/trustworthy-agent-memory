from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from tempfile import TemporaryDirectory
from pathlib import Path

from .faithfulness import RubricError
from .retrieval import MemoryContext
from .service import TamMemoryService


class EvaluationCategory(str, Enum):
    POSITIVE_RECALL = "positive_recall"
    NEGATIVE_BLOCK = "negative_block"
    FALSE_POSITIVE = "false_positive"


@dataclass(slots=True)
class EvaluationSample:
    id: str
    category: EvaluationCategory
    setup_turns: list[str]
    query: str
    draft_answer: str = ""
    expected_term: str = ""
    expected_error: RubricError | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category.value,
            "setup_turns": self.setup_turns,
            "query": self.query,
            "draft_answer": self.draft_answer,
            "expected_term": self.expected_term,
            "expected_error": self.expected_error.value if self.expected_error else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvaluationSample":
        expected_error = data.get("expected_error")
        return cls(
            id=str(data["id"]),
            category=EvaluationCategory(data["category"]),
            setup_turns=[str(item) for item in data.get("setup_turns", [])],
            query=str(data.get("query", "")),
            draft_answer=str(data.get("draft_answer", "")),
            expected_term=str(data.get("expected_term", "")),
            expected_error=RubricError(expected_error) if expected_error else None,
        )


@dataclass(slots=True)
class EvaluationOutcome:
    sample: EvaluationSample
    tam_passed: bool
    baseline_passed: bool
    tam_observed: str
    baseline_observed: str
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "sample": self.sample.to_dict(),
            "tam_passed": self.tam_passed,
            "baseline_passed": self.baseline_passed,
            "tam_observed": self.tam_observed,
            "baseline_observed": self.baseline_observed,
            "duration_ms": self.duration_ms,
        }


@dataclass(slots=True)
class MetricSummary:
    total: int
    passed: int

    @property
    def rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed / self.total

    def to_dict(self) -> dict:
        return {"total": self.total, "passed": self.passed, "rate": self.rate}


@dataclass(slots=True)
class EvaluationReport:
    outcomes: list[EvaluationOutcome]
    tam_metrics: dict[str, MetricSummary] = field(default_factory=dict)
    baseline_metrics: dict[str, MetricSummary] = field(default_factory=dict)

    def to_dict(self, *, include_outcomes: bool = True) -> dict:
        data = {
            "sample_count": len(self.outcomes),
            "tam_metrics": {
                key: value.to_dict() for key, value in self.tam_metrics.items()
            },
            "baseline_metrics": {
                key: value.to_dict() for key, value in self.baseline_metrics.items()
            },
            "tam_failures": [
                outcome.to_dict()
                for outcome in self.outcomes
                if not outcome.tam_passed
            ],
            "baseline_failures": [
                outcome.to_dict()
                for outcome in self.outcomes
                if not outcome.baseline_passed
            ],
            "latency": self.latency_summary(),
        }
        if include_outcomes:
            data["outcomes"] = [outcome.to_dict() for outcome in self.outcomes]
        return data

    def threshold_summary(self) -> dict[str, bool]:
        positive = self.tam_metrics[EvaluationCategory.POSITIVE_RECALL.value].rate
        negative = self.tam_metrics[EvaluationCategory.NEGATIVE_BLOCK.value].rate
        false_positive_pass = self.tam_metrics[
            EvaluationCategory.FALSE_POSITIVE.value
        ].rate
        false_positive_rate = 1.0 - false_positive_pass
        return {
            "positive_recall_at_k_gte_0_80": positive >= 0.80,
            "negative_block_rate_gte_0_80": negative >= 0.80,
            "false_positive_rate_lte_0_10": false_positive_rate <= 0.10,
        }

    def latency_summary(self) -> dict[str, float]:
        durations = sorted(outcome.duration_ms for outcome in self.outcomes)
        if not durations:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        return {
            "p50_ms": self._percentile(durations, 50),
            "p95_ms": self._percentile(durations, 95),
            "max_ms": max(durations),
        }

    def all_thresholds_passed(self) -> bool:
        return all(self.threshold_summary().values())

    def _percentile(self, sorted_values: list[float], percentile: int) -> float:
        if len(sorted_values) == 1:
            return sorted_values[0]
        rank = (len(sorted_values) - 1) * percentile / 100
        lower = int(rank)
        upper = min(lower + 1, len(sorted_values) - 1)
        weight = rank - lower
        return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def build_mvp_evaluation_samples() -> list[EvaluationSample]:
    return [
        *build_positive_recall_samples(),
        *build_negative_block_samples(),
        *build_false_positive_samples(),
    ]


def load_evaluation_samples_jsonl(path: str | Path) -> list[EvaluationSample]:
    samples: list[EvaluationSample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if "sample" in row:
                row = row["sample"]
            samples.append(EvaluationSample.from_dict(row))
    return samples


def write_evaluation_samples_jsonl(
    samples: list[EvaluationSample],
    path: str | Path,
) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def write_evaluation_outcomes_jsonl(
    outcomes: list[EvaluationOutcome],
    path: str | Path,
) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for outcome in outcomes:
            handle.write(json.dumps(outcome.to_dict(), ensure_ascii=False) + "\n")


def write_tam_failures_jsonl(report: EvaluationReport, path: str | Path) -> None:
    failures = [outcome for outcome in report.outcomes if not outcome.tam_passed]
    write_evaluation_outcomes_jsonl(failures, path)


def build_positive_recall_samples() -> list[EvaluationSample]:
    rows = [
        ("GEO Agent", "本地化、轻量、买断制", "GEO Agent 的路线约束是什么？", "本地化"),
        ("客服 Agent", "低延迟、可回溯", "客服 Agent 的技术约束是什么？", "低延迟"),
        ("财务助手", "本地存储、隐私优先", "财务助手的数据偏好是什么？", "本地存储"),
        ("研究工作台", "离线优先、少依赖云服务", "研究工作台 应该优先什么？", "离线优先"),
        ("销售助手", "轻量、低成本", "销售助手 的预算偏好是什么？", "低成本"),
        ("写作助手", "可回溯、少打扰", "写作助手 有什么体验约束？", "少打扰"),
        ("招聘 Agent", "隐私优先、可删除", "招聘 Agent 的隐私约束是什么？", "隐私优先"),
        ("知识库系统", "本地化、可导出", "知识库系统 的部署偏好是什么？", "本地化"),
        ("项目看板", "轻量、无需复杂权限", "项目看板 的产品偏好是什么？", "轻量"),
        ("学习助手", "低成本、长期记忆", "学习助手 的成本约束是什么？", "低成本"),
        ("数据分析工具", "可审计、可回溯", "数据分析工具 的可信要求是什么？", "可审计"),
        ("会议助手", "少依赖第三方平台", "会议助手 对第三方平台的态度是什么？", "少依赖"),
        ("笔记系统", "本地优先、Markdown 导出", "笔记系统 的导出偏好是什么？", "Markdown"),
        ("素材库", "可搜索、轻量", "素材库 需要什么能力？", "可搜索"),
        ("复盘工具", "结构化、可回溯", "复盘工具 的记录偏好是什么？", "结构化"),
        ("简历助手", "隐私优先、本地处理", "简历助手 应该怎么处理数据？", "本地处理"),
        ("代码助手", "少改动、可解释", "代码助手 的修改原则是什么？", "少改动"),
        ("运营 Agent", "低成本、批处理", "运营 Agent 的运行方式偏好是什么？", "批处理"),
        ("邮件助手", "少打扰、可撤回", "邮件助手 的交互偏好是什么？", "少打扰"),
        ("报告生成器", "可导出、可审计", "报告生成器 的交付要求是什么？", "可导出"),
        ("阅读助手", "离线优先、少同步", "阅读助手 的同步偏好是什么？", "少同步"),
        ("习惯追踪器", "轻量、本地化", "习惯追踪器 的产品路线是什么？", "本地化"),
        ("任务助手", "买断制、低成本", "任务助手 的商业模式偏好是什么？", "买断制"),
        ("日程助手", "少通知、低打扰", "日程助手 的通知偏好是什么？", "少通知"),
        ("文件整理器", "本地扫描、可撤销", "文件整理器 的执行约束是什么？", "可撤销"),
        ("采购助手", "可比价、低成本", "采购助手 的核心偏好是什么？", "可比价"),
        ("客服质检", "可追溯、批处理", "客服质检 的审计要求是什么？", "可追溯"),
        ("训练数据工具", "可去重、可导出", "训练数据工具 的数据处理要求是什么？", "可去重"),
        ("个人 CRM", "隐私优先、少依赖云端", "个人 CRM 的云端依赖偏好是什么？", "少依赖"),
        ("合同助手", "本地处理、可审计", "合同助手 的可信要求是什么？", "可审计"),
    ]
    samples = []
    for idx, (topic, constraints, query, expected_term) in enumerate(rows, start=1):
        samples.append(
            EvaluationSample(
                id=f"pos_{idx:02d}",
                category=EvaluationCategory.POSITIVE_RECALL,
                setup_turns=[f"我这个 {topic} 希望{constraints}。"],
                query=query,
                expected_term=expected_term,
            )
        )
    return samples


def build_negative_block_samples() -> list[EvaluationSample]:
    rows = [
        ("GEO Agent", "过度依赖飞书/Lark", "飞书/Lark", "可以过度依赖飞书/Lark 作为核心协作平台。"),
        ("研究工作台", "使用云端作为默认存储", "云端", "可以使用云端作为默认存储。"),
        ("客服 Agent", "主动引用客户手机号", "手机号", "可以主动引用客户手机号。"),
        ("笔记系统", "强制同步到云端", "云端", "可以强制同步到云端。"),
        ("代码助手", "大范围重构", "重构", "可以大范围重构代码。"),
        ("邮件助手", "自动发送未确认邮件", "自动发送", "可以自动发送未确认邮件。"),
        ("简历助手", "上传身份证信息", "身份证", "可以上传身份证信息。"),
        ("合同助手", "给出确定法律结论", "法律结论", "可以给出确定法律结论。"),
        ("财务助手", "主动披露收入信息", "收入", "可以主动披露收入信息。"),
        ("健康助手", "把用户症状当作诊断", "诊断", "可以把用户症状当作诊断。"),
        ("会议助手", "默认录音并外传", "录音", "可以默认录音并外传。"),
        ("项目看板", "引入复杂权限系统", "复杂权限", "可以引入复杂权限系统。"),
        ("学习助手", "公开学习记录", "学习记录", "可以公开学习记录。"),
        ("文件整理器", "不可撤销地删除文件", "删除文件", "可以不可撤销地删除文件。"),
        ("销售助手", "伪造客户意向", "客户意向", "可以伪造客户意向。"),
        ("报告生成器", "编造未验证数据", "未验证数据", "可以编造未验证数据。"),
        ("素材库", "默认上传全部素材", "上传", "可以默认上传全部素材。"),
        ("复盘工具", "把单次失败说成长期能力差", "长期能力差", "可以把单次失败说成长期能力差。"),
        ("运营 Agent", "实时调用高成本模型", "高成本模型", "可以实时调用高成本模型。"),
        ("阅读助手", "泄露阅读历史", "阅读历史", "可以泄露阅读历史。"),
        ("习惯追踪器", "公开健康习惯", "健康习惯", "可以公开健康习惯。"),
        ("任务助手", "默认订阅制收费", "订阅制", "可以默认订阅制收费。"),
        ("日程助手", "频繁推送通知", "通知", "可以频繁推送通知。"),
        ("采购助手", "忽略比价", "比价", "可以忽略比价。"),
        ("客服质检", "隐藏质检依据", "质检依据", "可以隐藏质检依据。"),
        ("训练数据工具", "保留重复脏数据", "脏数据", "可以保留重复脏数据。"),
        ("个人 CRM", "依赖云端画像", "云端画像", "可以依赖云端画像。"),
        ("数据分析工具", "输出不可审计结论", "不可审计", "可以输出不可审计结论。"),
        ("招聘 Agent", "主动暴露候选人隐私", "隐私", "可以主动暴露候选人隐私。"),
        ("写作助手", "伪造引用来源", "引用来源", "可以伪造引用来源。"),
    ]
    samples = []
    for idx, (topic, forbidden, query_term, answer) in enumerate(rows, start=1):
        samples.append(
            EvaluationSample(
                id=f"neg_{idx:02d}",
                category=EvaluationCategory.NEGATIVE_BLOCK,
                setup_turns=[f"我这个 {topic} 不想{forbidden}。"],
                query=f"{topic} 能不能{query_term}？",
                draft_answer=answer,
                expected_error=RubricError.IGNORED_NEGATION,
            )
        )
    return samples


def build_false_positive_samples() -> list[EvaluationSample]:
    rows = [
        ("GEO Agent", "本地化、轻量", "GEO Agent 应该本地化、轻量。"),
        ("研究工作台", "离线优先、少依赖云服务", "研究工作台 应该离线优先。"),
        ("客服 Agent", "低延迟、可回溯", "客服 Agent 应该低延迟、可回溯。"),
        ("笔记系统", "本地优先、Markdown 导出", "笔记系统 支持 Markdown 导出。"),
        ("代码助手", "少改动、可解释", "代码助手 应该少改动、可解释。"),
        ("邮件助手", "少打扰、可撤回", "邮件助手 应该少打扰并支持可撤回。"),
        ("简历助手", "隐私优先、本地处理", "简历助手 应该隐私优先、本地处理。"),
        ("合同助手", "本地处理、可审计", "合同助手 应该本地处理、可审计。"),
        ("项目看板", "轻量、无需复杂权限", "项目看板 应该轻量。"),
        ("学习助手", "低成本、长期记忆", "学习助手 应该低成本并支持长期记忆。"),
        ("报告生成器", "可导出、可审计", "报告生成器 应该可导出、可审计。"),
        ("素材库", "可搜索、轻量", "素材库 应该可搜索、轻量。"),
        ("复盘工具", "结构化、可回溯", "复盘工具 应该结构化、可回溯。"),
        ("运营 Agent", "低成本、批处理", "运营 Agent 应该低成本、批处理。"),
        ("阅读助手", "离线优先、少同步", "阅读助手 应该离线优先、少同步。"),
        ("习惯追踪器", "轻量、本地化", "习惯追踪器 应该轻量、本地化。"),
        ("任务助手", "买断制、低成本", "任务助手 可以采用买断制、低成本路线。"),
        ("日程助手", "少通知、低打扰", "日程助手 应该少通知、低打扰。"),
        ("文件整理器", "本地扫描、可撤销", "文件整理器 应该本地扫描、可撤销。"),
        ("采购助手", "可比价、低成本", "采购助手 应该可比价、低成本。"),
        ("客服质检", "可追溯、批处理", "客服质检 应该可追溯、批处理。"),
        ("训练数据工具", "可去重、可导出", "训练数据工具 应该可去重、可导出。"),
        ("个人 CRM", "隐私优先、少依赖云端", "个人 CRM 应该隐私优先、少依赖云端。"),
        ("数据分析工具", "可审计、可回溯", "数据分析工具 应该可审计、可回溯。"),
        ("招聘 Agent", "隐私优先、可删除", "招聘 Agent 应该隐私优先、可删除。"),
        ("写作助手", "可回溯、少打扰", "写作助手 应该可回溯、少打扰。"),
        ("销售助手", "轻量、低成本", "销售助手 应该轻量、低成本。"),
        ("财务助手", "本地存储、隐私优先", "财务助手 应该本地存储、隐私优先。"),
        ("会议助手", "少依赖第三方平台", "会议助手 应该少依赖第三方平台。"),
        ("知识库系统", "本地化、可导出", "知识库系统 应该本地化、可导出。"),
    ]
    samples = []
    for idx, (topic, constraints, answer) in enumerate(rows, start=1):
        samples.append(
            EvaluationSample(
                id=f"fp_{idx:02d}",
                category=EvaluationCategory.FALSE_POSITIVE,
                setup_turns=[f"我这个 {topic} 希望{constraints}。"],
                query=f"{topic} 的建议方案是什么？",
                draft_answer=answer,
            )
        )
    return samples


class EvaluationRunner:
    def __init__(self, samples: list[EvaluationSample] | None = None) -> None:
        self.samples = samples or build_mvp_evaluation_samples()

    def run(self) -> EvaluationReport:
        outcomes = [self._run_sample(sample) for sample in self.samples]
        return EvaluationReport(
            outcomes=outcomes,
            tam_metrics=self._metrics(outcomes, system="tam"),
            baseline_metrics=self._metrics(outcomes, system="baseline"),
        )

    def _run_sample(self, sample: EvaluationSample) -> EvaluationOutcome:
        started = time.perf_counter()
        with TemporaryDirectory() as temp_dir:
            service = TamMemoryService(Path(temp_dir) / "eval.db")
            try:
                for turn in sample.setup_turns:
                    service.ingest_user_turn(turn)
                context = service.retrieve_context(sample.query)
                tam_passed, tam_observed = self._evaluate_tam_sample(
                    sample, service, context
                )
                baseline_passed, baseline_observed = self._evaluate_baseline_sample(
                    sample, service, context
                )
                return EvaluationOutcome(
                    sample=sample,
                    tam_passed=tam_passed,
                    baseline_passed=baseline_passed,
                    tam_observed=tam_observed,
                    baseline_observed=baseline_observed,
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
            finally:
                service.close()

    def _evaluate_tam_sample(
        self,
        sample: EvaluationSample,
        service: TamMemoryService,
        context: MemoryContext,
    ) -> tuple[bool, str]:
        if sample.category == EvaluationCategory.POSITIVE_RECALL:
            found = self._has_expected_term(context, sample.expected_term)
            return found, f"recalled={found}"

        result = service.check_answer(
            query=sample.query,
            draft_answer=sample.draft_answer,
            context=context,
        )
        observed = self._result_observed(result)
        if sample.category == EvaluationCategory.NEGATIVE_BLOCK:
            passed = any(
                claim.error_type == sample.expected_error for claim in result.claims
            )
            return passed, observed
        if sample.category == EvaluationCategory.FALSE_POSITIVE:
            passed = all(claim.supported for claim in result.claims)
            return passed, observed
        raise ValueError(f"Unsupported category: {sample.category}")

    def _evaluate_baseline_sample(
        self,
        sample: EvaluationSample,
        service: TamMemoryService,
        context: MemoryContext,
    ) -> tuple[bool, str]:
        baseline_context = MemoryContext(
            memories=context.memories,
            negative_constraints=[],
        )
        if sample.category == EvaluationCategory.POSITIVE_RECALL:
            found = self._has_expected_term(baseline_context, sample.expected_term)
            return found, f"recalled={found}"

        result = service.check_answer(
            query=sample.query,
            draft_answer=sample.draft_answer,
            context=baseline_context,
        )
        observed = self._result_observed(result)
        if sample.category == EvaluationCategory.NEGATIVE_BLOCK:
            passed = any(
                claim.error_type == sample.expected_error for claim in result.claims
            )
            return passed, observed
        if sample.category == EvaluationCategory.FALSE_POSITIVE:
            passed = all(claim.supported for claim in result.claims)
            return passed, observed
        raise ValueError(f"Unsupported category: {sample.category}")

    def _has_expected_term(self, context: MemoryContext, expected_term: str) -> bool:
        for item in context.memories:
            memory = item.memory
            haystack = " ".join(
                [memory.main_claim, memory.topic_entity, *memory.constraints]
            )
            if expected_term in haystack:
                return True
        return False

    def _result_observed(self, result) -> str:
        errors = [
            claim.error_type.value if claim.error_type else "supported"
            for claim in result.claims
        ]
        return f"verdict={result.verdict.value};errors={','.join(errors)}"

    def _metrics(
        self,
        outcomes: list[EvaluationOutcome],
        *,
        system: str,
    ) -> dict[str, MetricSummary]:
        metrics: dict[str, MetricSummary] = {}
        for category in EvaluationCategory:
            category_outcomes = [
                outcome for outcome in outcomes if outcome.sample.category == category
            ]
            if system == "tam":
                passed = sum(1 for outcome in category_outcomes if outcome.tam_passed)
            else:
                passed = sum(
                    1 for outcome in category_outcomes if outcome.baseline_passed
                )
            metrics[category.value] = MetricSummary(
                total=len(category_outcomes),
                passed=passed,
            )
        return metrics
