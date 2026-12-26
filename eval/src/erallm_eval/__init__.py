"""EraLLM **Evaluation** context (`Subject`, `Protocol`, `Evidence`, runner, graders, stats)."""

from __future__ import annotations

from erallm_eval.graders import (
    classify_truncation,
    detect_repetition_loop,
    extract_gsm8k_answer,
    extract_mmlu_answer,
    grade_gsm8k,
    grade_ifeval,
    grade_mmlu,
)
from erallm_eval.protocol import Evidence, Protocol, Subject
from erallm_eval.runner import (
    PromptMode,
    ReplayCheckSummary,
    ReplayMismatch,
    RunConfig,
    RunSummary,
    ServerProfile,
    build_completion_payload,
    run_benchmark,
)
from erallm_eval.schema import (
    ComparisonRecord,
    EvidenceBundle,
    PackManifest,
    RunRecord,
    ScoreSummary,
    inspect_checkpoint_manifest,
    verify_pack,
)
from erallm_eval.stats import (
    McNemarResult,
    PairedDelta,
    compare_binary_metrics,
    exact_mcnemar,
    holm_bonferroni,
    paired_bootstrap_diff,
    paired_bootstrap_ratio,
    stratified_paired_bootstrap_diff,
    stratified_paired_bootstrap_ratio,
)

__version__ = "0.2.0"

__all__ = [
    "ComparisonRecord",
    "Evidence",
    "EvidenceBundle",
    "McNemarResult",
    "PackManifest",
    "PairedDelta",
    "PromptMode",
    "Protocol",
    "ReplayCheckSummary",
    "ReplayMismatch",
    "RunConfig",
    "RunRecord",
    "RunSummary",
    "ScoreSummary",
    "ServerProfile",
    "Subject",
    "__version__",
    "build_completion_payload",
    "classify_truncation",
    "compare_binary_metrics",
    "detect_repetition_loop",
    "exact_mcnemar",
    "extract_gsm8k_answer",
    "extract_mmlu_answer",
    "grade_gsm8k",
    "grade_ifeval",
    "grade_mmlu",
    "holm_bonferroni",
    "inspect_checkpoint_manifest",
    "paired_bootstrap_diff",
    "paired_bootstrap_ratio",
    "run_benchmark",
    "stratified_paired_bootstrap_diff",
    "stratified_paired_bootstrap_ratio",
    "verify_pack",
]
