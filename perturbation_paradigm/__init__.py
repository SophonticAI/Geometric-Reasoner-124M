"""Eval-only Perturbation Paradigm engine."""

from .records import (
    AnswerContract,
    PairRecord,
    PairSide,
    RecordValidationError,
    SourceRef,
    ValidationRef,
)
from .handoff import (
    HandoffValidationError,
    PAIR_RESULT_SCHEMA_VERSION,
    TEST_CURRICULUM_SCHEMA_VERSION,
    build_pair_result,
    build_test_curriculum_manifest,
    validate_demo_pair_metadata,
    validate_pair_result,
    write_pair_results,
)
from .scoring import PairMetrics, PairPrediction, score_predictions
from .minibench_demo import MiniBenchDemoError, build_minibench_curriculum

__all__ = [
    "AnswerContract",
    "PairMetrics",
    "PairPrediction",
    "PairRecord",
    "PairSide",
    "RecordValidationError",
    "SourceRef",
    "ValidationRef",
    "score_predictions",
    "HandoffValidationError",
    "PAIR_RESULT_SCHEMA_VERSION",
    "TEST_CURRICULUM_SCHEMA_VERSION",
    "build_pair_result",
    "build_test_curriculum_manifest",
    "validate_demo_pair_metadata",
    "validate_pair_result",
    "write_pair_results",
    "MiniBenchDemoError",
    "build_minibench_curriculum",
]
