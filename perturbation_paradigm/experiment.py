"""Public comparison specification and mechanism-blind local orchestration.

The public repository owns the comparison protocol, immutable requests, scored
outputs, and release manifests. Model-specific training and inference remain in
local sidecars and cross this boundary only through file-based request/response
contracts and hash-bound lineage receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .demo import DEMO_SCHEMA_VERSION, validate_demo_bundle, write_demo_bundle
from .handoff import (
    PAIR_RESULT_SCHEMA_VERSION,
    build_pair_result,
    load_pair_results,
    validate_pair_result,
    write_pair_results,
)
from .io import load_pairs
from .records import PairRecord, canonical_json


COMPARISON_EXPERIMENT_SCHEMA_VERSION = (
    "perturbation-paradigm/ComparisonExperiment/v1"
)
LINEAGE_RECEIPT_SCHEMA_VERSION = "perturbation-paradigm/LineageReceipt/v1"
LOCAL_RUN_PLAN_SCHEMA_VERSION = "perturbation-paradigm/LocalRunPlan/v1"
INFERENCE_REQUEST_SCHEMA_VERSION = "perturbation-paradigm/InferenceRequest/v1"
INFERENCE_RESPONSE_SCHEMA_VERSION = "perturbation-paradigm/InferenceResponse/v1"
DEMO_RESULT_SET_SCHEMA_VERSION = "perturbation-paradigm/DemoResultSet/v1"
DEVELOPMENTAL_RESULT_SET_SCHEMA_VERSION = (
    "perturbation-paradigm/DevelopmentalResultSet/v1"
)

_TRAINING_PARADIGMS = frozenset(
    {
        "vanilla",
        "chain_of_thought",
        "coconut_expanded_curriculum",
        "geometric_reasoning",
        "scale_comparison",
    }
)
_ROLES = frozenset({"untuned_floor", "matched_control", "candidate", "scale_panel"})
_SPEC_STATUSES = frozenset({"draft", "ready", "completed"})
_BUDGET_STATUSES = frozenset({"pending_checkpoint_census", "pending_time_cap", "frozen"})
_SAMPLE_DESIGN_STATUSES = frozenset({"proposed", "frozen"})
_ARTIFACT_STATUSES = frozenset({"pending", "frozen"})
_PREDICTION_MODES = frozenset({"greedy_generation", "closed_choice_log_probability"})
_PRIMARY_METRICS = (
    "original_accuracy",
    "strict_flip_rate",
)
_MATCHED_BUDGET_FIELDS = (
    "example_presentations",
    "optimizer_updates",
    "time_cap_seconds",
    "context_window_tokens",
    "target_level_ordinal",
)
_PRESENTATION_KINDS = (
    "difficulty_survival",
    "developmental_retention",
    "perturbation_selectivity",
)


class ExperimentValidationError(ValueError):
    """Raised when comparison or local-run state is incomplete or inconsistent."""


def sha256_file(path: str | Path) -> str:
    """Return a tagged SHA256 for one file."""

    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def sha256_path(path: str | Path) -> str:
    """Hash a file or a directory tree without recording its absolute path."""

    source = Path(path)
    if source.is_file():
        return sha256_file(source)
    if not source.is_dir():
        raise ExperimentValidationError("artifact path must be a file or directory")
    digest = hashlib.sha256()
    files = sorted(item for item in source.rglob("*") if item.is_file())
    if not files:
        raise ExperimentValidationError("artifact directory must contain at least one file")
    for item in files:
        relative = item.relative_to(source).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(item).removeprefix("sha256:")))
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def validate_comparison_experiment(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the public, mechanism-free comparison specification."""

    _expect_keys(
        data,
        required={
            "schema_version",
            "experiment_id",
            "title",
            "status",
            "objective",
            "benchmark",
            "conditions",
            "assessment",
            "presentations",
            "artifacts",
            "release_gates",
            "disclosure",
        },
        context="experiment",
    )
    if data["schema_version"] != COMPARISON_EXPERIMENT_SCHEMA_VERSION:
        raise ExperimentValidationError("unsupported comparison experiment schema")
    experiment_id = _identifier(data["experiment_id"], "experiment.experiment_id")
    _nonempty(data["title"], "experiment.title")
    status = _choice(data["status"], _SPEC_STATUSES, "experiment.status")
    if data["objective"] != "results_comparison":
        raise ExperimentValidationError("experiment.objective must be results_comparison")

    benchmark = _mapping(data["benchmark"], "experiment.benchmark")
    _expect_keys(
        benchmark,
        required={"benchmark_id", "display_name", "license", "citation", "task_families", "levels"},
        context="experiment.benchmark",
    )
    _identifier(benchmark["benchmark_id"], "experiment.benchmark.benchmark_id")
    for key in ("display_name", "license", "citation"):
        _nonempty(benchmark[key], f"experiment.benchmark.{key}")
    task_families = _string_list(
        benchmark["task_families"], "experiment.benchmark.task_families"
    )
    if len(set(task_families)) != len(task_families):
        raise ExperimentValidationError("benchmark task_families must be unique")
    levels = _sequence(benchmark["levels"], "experiment.benchmark.levels")
    if not levels:
        raise ExperimentValidationError("benchmark levels must not be empty")
    rendered_ordinals: list[int] = []
    level_ids: set[str] = set()
    for index, raw_level in enumerate(levels):
        level = _mapping(raw_level, f"experiment.benchmark.levels[{index}]")
        _expect_keys(
            level,
            required={
                "level_id",
                "display_name",
                "ordinal",
                "hops_min",
                "hops_max",
                "distractors_min",
                "distractors_max",
            },
            context=f"experiment.benchmark.levels[{index}]",
        )
        level_id = _identifier(level["level_id"], f"levels[{index}].level_id")
        if level_id in level_ids:
            raise ExperimentValidationError(f"duplicate level_id: {level_id}")
        level_ids.add(level_id)
        _nonempty(level["display_name"], f"levels[{index}].display_name")
        ordinal = _integer(level["ordinal"], f"levels[{index}].ordinal", minimum=1)
        rendered_ordinals.append(ordinal)
        for low_key, high_key in (
            ("hops_min", "hops_max"),
            ("distractors_min", "distractors_max"),
        ):
            low = _integer(level[low_key], f"levels[{index}].{low_key}", minimum=0)
            high = _integer(level[high_key], f"levels[{index}].{high_key}", minimum=0)
            if low > high:
                raise ExperimentValidationError(f"levels[{index}].{low_key} must be <= {high_key}")
    if rendered_ordinals != list(range(1, len(levels) + 1)):
        raise ExperimentValidationError("benchmark levels must be ordered contiguously from 1")

    conditions = _sequence(data["conditions"], "experiment.conditions")
    if not conditions:
        raise ExperimentValidationError("experiment.conditions must not be empty")
    model_ids: set[str] = set()
    paradigms: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    trained_model_ids: list[str] = []
    for index, raw_condition in enumerate(conditions):
        condition = _mapping(raw_condition, f"experiment.conditions[{index}]")
        _expect_keys(
            condition,
            required={
                "model_id",
                "display_name",
                "parameter_count",
                "training_paradigm",
                "role",
                "training_required",
            },
            context=f"experiment.conditions[{index}]",
        )
        model_id = _identifier(condition["model_id"], f"conditions[{index}].model_id")
        if model_id in model_ids:
            raise ExperimentValidationError(f"duplicate model_id: {model_id}")
        model_ids.add(model_id)
        _nonempty(condition["display_name"], f"conditions[{index}].display_name")
        _integer(condition["parameter_count"], f"conditions[{index}].parameter_count", minimum=1)
        paradigm = _choice(
            condition["training_paradigm"],
            _TRAINING_PARADIGMS,
            f"conditions[{index}].training_paradigm",
        )
        role = _choice(condition["role"], _ROLES, f"conditions[{index}].role")
        training_required = _boolean(
            condition["training_required"], f"conditions[{index}].training_required"
        )
        if paradigm == "vanilla" and training_required:
            raise ExperimentValidationError("vanilla condition cannot require task training")
        if paradigm != "vanilla" and role != "scale_panel" and not training_required:
            raise ExperimentValidationError("trained matched conditions must require training")
        if training_required:
            trained_model_ids.append(model_id)
        paradigms[paradigm] += 1
        roles[role] += 1
    if roles["untuned_floor"] != 1 or roles["candidate"] != 1:
        raise ExperimentValidationError("core comparison requires one untuned floor and one candidate")
    required_core = {
        "vanilla",
        "chain_of_thought",
        "coconut_expanded_curriculum",
        "geometric_reasoning",
    }
    if not required_core.issubset(paradigms):
        raise ExperimentValidationError(
            "core comparison requires vanilla, CoT, expanded-curriculum COCONUT, and geometric reasoning"
        )

    assessment = _mapping(data["assessment"], "experiment.assessment")
    _expect_keys(
        assessment,
        required={
            "kind",
            "common_origin_required",
            "checkpoint_policy",
            "matched_budget_fields",
            "budget",
            "sample_design",
            "evaluation",
            "primary_metrics",
        },
        context="experiment.assessment",
    )
    if assessment["kind"] != "matched_continuation":
        raise ExperimentValidationError("assessment.kind must be matched_continuation")
    if assessment["common_origin_required"] is not True:
        raise ExperimentValidationError("assessment.common_origin_required must be true")
    if assessment["checkpoint_policy"] != "resume_verified_lineage":
        raise ExperimentValidationError(
            "assessment.checkpoint_policy must be resume_verified_lineage"
        )
    matched_fields = _string_list(
        assessment["matched_budget_fields"], "assessment.matched_budget_fields"
    )
    if tuple(matched_fields) != _MATCHED_BUDGET_FIELDS:
        raise ExperimentValidationError(
            "assessment.matched_budget_fields must use the canonical ordered fields"
        )
    budget = _mapping(assessment["budget"], "assessment.budget")
    _expect_keys(
        budget,
        required={"status", *_MATCHED_BUDGET_FIELDS},
        context="assessment.budget",
    )
    budget_status = _choice(budget["status"], _BUDGET_STATUSES, "assessment.budget.status")
    for field in _MATCHED_BUDGET_FIELDS:
        value = budget[field]
        if value is None:
            if budget_status == "frozen":
                raise ExperimentValidationError(f"frozen assessment budget requires {field}")
            continue
        _integer(value, f"assessment.budget.{field}", minimum=1)
    sample_design = _mapping(assessment["sample_design"], "assessment.sample_design")
    _expect_keys(
        sample_design,
        required={
            "status",
            "unit",
            "level_count",
            "task_family_count",
            "pairs_per_level",
            "pairs_per_task_family_per_level",
            "flip_pairs_per_task_family_per_level",
            "hold_pairs_per_task_family_per_level",
            "total_pairs",
            "answer_events_per_checkpoint",
        },
        context="assessment.sample_design",
    )
    sample_design_status = _choice(
        sample_design["status"],
        _SAMPLE_DESIGN_STATUSES,
        "assessment.sample_design.status",
    )
    if sample_design["unit"] != "original_perturbed_pair":
        raise ExperimentValidationError(
            "assessment.sample_design.unit must be original_perturbed_pair"
        )
    sample_fields = (
        "level_count",
        "task_family_count",
        "pairs_per_level",
        "pairs_per_task_family_per_level",
        "flip_pairs_per_task_family_per_level",
        "hold_pairs_per_task_family_per_level",
        "total_pairs",
        "answer_events_per_checkpoint",
    )
    for field in sample_fields:
        minimum = 0 if field == "hold_pairs_per_task_family_per_level" else 1
        _integer(sample_design[field], f"assessment.sample_design.{field}", minimum=minimum)
    if sample_design["level_count"] != len(levels):
        raise ExperimentValidationError("sample design level_count does not match benchmark")
    if sample_design["task_family_count"] != len(task_families):
        raise ExperimentValidationError(
            "sample design task_family_count does not match benchmark"
        )
    if sample_design["pairs_per_level"] != (
        sample_design["task_family_count"]
        * sample_design["pairs_per_task_family_per_level"]
    ):
        raise ExperimentValidationError("sample design pairs_per_level is inconsistent")
    if sample_design["pairs_per_task_family_per_level"] != (
        sample_design["flip_pairs_per_task_family_per_level"]
        + sample_design["hold_pairs_per_task_family_per_level"]
    ):
        raise ExperimentValidationError("sample design flip/hold allocation is inconsistent")
    if sample_design["total_pairs"] != (
        sample_design["level_count"] * sample_design["pairs_per_level"]
    ):
        raise ExperimentValidationError("sample design total_pairs is inconsistent")
    if sample_design["answer_events_per_checkpoint"] != 2 * sample_design["total_pairs"]:
        raise ExperimentValidationError(
            "sample design answer_events_per_checkpoint is inconsistent"
        )
    evaluation = _mapping(assessment["evaluation"], "assessment.evaluation")
    _expect_keys(
        evaluation,
        required={"prediction_mode", "temperature", "parser_contract", "parse_failures"},
        context="assessment.evaluation",
    )
    _choice(
        evaluation["prediction_mode"],
        _PREDICTION_MODES,
        "assessment.evaluation.prediction_mode",
    )
    temperature = _number(evaluation["temperature"], "assessment.evaluation.temperature")
    if not 0 <= temperature <= 2:
        raise ExperimentValidationError("assessment.evaluation.temperature must be in [0, 2]")
    _nonempty(evaluation["parser_contract"], "assessment.evaluation.parser_contract")
    if evaluation["parse_failures"] != "incorrect":
        raise ExperimentValidationError("assessment.evaluation.parse_failures must be incorrect")
    if tuple(_string_list(assessment["primary_metrics"], "assessment.primary_metrics")) != _PRIMARY_METRICS:
        raise ExperimentValidationError("assessment.primary_metrics must use the canonical order")
    presentations = _sequence(data["presentations"], "experiment.presentations")
    if len(presentations) != len(_PRESENTATION_KINDS):
        raise ExperimentValidationError("experiment requires exactly three core presentations")
    rendered_kinds: list[str] = []
    presentation_ids: set[str] = set()
    for index, raw_presentation in enumerate(presentations):
        presentation = _mapping(raw_presentation, f"experiment.presentations[{index}]")
        _expect_keys(
            presentation,
            required={
                "presentation_id",
                "kind",
                "title",
                "question",
                "required_dimensions",
            },
            context=f"experiment.presentations[{index}]",
        )
        presentation_id = _identifier(
            presentation["presentation_id"],
            f"experiment.presentations[{index}].presentation_id",
        )
        if presentation_id in presentation_ids:
            raise ExperimentValidationError(f"duplicate presentation_id: {presentation_id}")
        presentation_ids.add(presentation_id)
        kind = _nonempty(presentation["kind"], f"experiment.presentations[{index}].kind")
        if kind not in _PRESENTATION_KINDS:
            raise ExperimentValidationError(f"unsupported presentation kind: {kind}")
        rendered_kinds.append(kind)
        _nonempty(presentation["title"], f"experiment.presentations[{index}].title")
        _nonempty(presentation["question"], f"experiment.presentations[{index}].question")
        dimensions = _string_list(
            presentation["required_dimensions"],
            f"experiment.presentations[{index}].required_dimensions",
        )
        if not dimensions or len(set(dimensions)) != len(dimensions):
            raise ExperimentValidationError("presentation dimensions must be non-empty and unique")
    if tuple(rendered_kinds) != _PRESENTATION_KINDS:
        raise ExperimentValidationError("presentations must use the canonical ordered trilogy")

    artifacts = _mapping(data["artifacts"], "experiment.artifacts")
    _expect_keys(
        artifacts,
        required={"training_curriculum", "test_curriculum"},
        context="experiment.artifacts",
    )
    training_artifact = _mapping(artifacts["training_curriculum"], "artifacts.training_curriculum")
    _expect_keys(
        training_artifact,
        required={"artifact_id", "sha256", "row_count", "level_scope"},
        context="artifacts.training_curriculum",
    )
    _identifier(training_artifact["artifact_id"], "training_curriculum.artifact_id")
    _sha256(training_artifact["sha256"], "training_curriculum.sha256")
    _integer(training_artifact["row_count"], "training_curriculum.row_count", minimum=1)
    _nonempty(training_artifact["level_scope"], "training_curriculum.level_scope")
    test_artifact = _mapping(artifacts["test_curriculum"], "artifacts.test_curriculum")
    _expect_keys(
        test_artifact,
        required={"status", "curriculum_id", "sha256", "pair_count"},
        context="artifacts.test_curriculum",
    )
    test_status = _choice(test_artifact["status"], _ARTIFACT_STATUSES, "test_curriculum.status")
    _identifier(test_artifact["curriculum_id"], "test_curriculum.curriculum_id")
    if test_artifact["sha256"] is None:
        if test_status == "frozen":
            raise ExperimentValidationError("frozen test curriculum requires sha256")
    else:
        _sha256(test_artifact["sha256"], "test_curriculum.sha256")
    if test_artifact["pair_count"] is None:
        if test_status == "frozen":
            raise ExperimentValidationError("frozen test curriculum requires pair_count")
    else:
        _integer(test_artifact["pair_count"], "test_curriculum.pair_count", minimum=1)
        if (
            test_status == "frozen"
            and test_artifact["pair_count"] != sample_design["total_pairs"]
        ):
            raise ExperimentValidationError(
                "frozen test curriculum pair_count does not match sample design"
            )

    gates = _mapping(data["release_gates"], "experiment.release_gates")
    gate_keys = {
        "checkpoint_custody",
        "lineage_receipts",
        "frozen_test_curriculum",
        "complete_results",
        "schema_validation",
    }
    _expect_keys(gates, required=gate_keys, context="experiment.release_gates")
    for key in gate_keys:
        _boolean(gates[key], f"experiment.release_gates.{key}")
    if status == "ready":
        required_ready = gate_keys - {"complete_results"}
        if any(not gates[key] for key in required_ready) or gates["complete_results"]:
            raise ExperimentValidationError("ready status has inconsistent release gates")
        if (
            budget_status != "frozen"
            or sample_design_status != "frozen"
            or test_status != "frozen"
        ):
            raise ExperimentValidationError(
                "ready status requires frozen budget, sample design, and test curriculum"
            )
    if status == "completed" and not all(gates.values()):
        raise ExperimentValidationError("completed status requires every release gate")
    if status == "completed" and (
        budget_status != "frozen"
        or sample_design_status != "frozen"
        or test_status != "frozen"
    ):
        raise ExperimentValidationError(
            "completed status requires frozen budget, sample design, and test curriculum"
        )

    disclosure = _mapping(data["disclosure"], "experiment.disclosure")
    expected_disclosure = {
        "public_results_comparison_only": True,
        "contains_checkpoint_paths": False,
        "contains_model_internals": False,
        "contains_training_recipe": False,
        "contains_private_telemetry": False,
    }
    _expect_keys(disclosure, required=set(expected_disclosure), context="experiment.disclosure")
    for key, expected in expected_disclosure.items():
        if disclosure[key] is not expected:
            raise ExperimentValidationError(f"experiment.disclosure.{key} must be {expected}")

    return {
        "experiment_id": experiment_id,
        "status": status,
        "condition_count": len(conditions),
        "trained_condition_count": len(trained_model_ids),
        "level_count": len(levels),
        "presentation_count": len(presentations),
        "budget_status": budget_status,
        "sample_design_status": sample_design_status,
        "test_curriculum_status": test_status,
    }


def validate_lineage_receipt(
    data: Mapping[str, Any], spec: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate one public-safe continuation receipt against the experiment."""

    validate_comparison_experiment(spec)
    _expect_keys(
        data,
        required={
            "schema_version",
            "experiment_id",
            "model_id",
            "common_origin_sha256",
            "input_checkpoint_sha256",
            "output_checkpoint_sha256",
            "training_curriculum_sha256",
            "cumulative_budget",
            "observed",
            "verified_at",
            "disclosure",
        },
        context="lineage_receipt",
    )
    if data["schema_version"] != LINEAGE_RECEIPT_SCHEMA_VERSION:
        raise ExperimentValidationError("unsupported lineage receipt schema")
    if data["experiment_id"] != spec["experiment_id"]:
        raise ExperimentValidationError("lineage receipt experiment_id mismatch")
    model_id = _identifier(data["model_id"], "lineage_receipt.model_id")
    trained_ids = {
        condition["model_id"]
        for condition in spec["conditions"]
        if condition["training_required"]
    }
    if model_id not in trained_ids:
        raise ExperimentValidationError("lineage receipt is not for a trained condition")
    for key in (
        "common_origin_sha256",
        "input_checkpoint_sha256",
        "output_checkpoint_sha256",
        "training_curriculum_sha256",
    ):
        _sha256(data[key], f"lineage_receipt.{key}")
    if data["training_curriculum_sha256"] != spec["artifacts"]["training_curriculum"]["sha256"]:
        raise ExperimentValidationError("lineage receipt training curriculum mismatch")
    cumulative = _mapping(data["cumulative_budget"], "lineage_receipt.cumulative_budget")
    _expect_keys(cumulative, required=set(_MATCHED_BUDGET_FIELDS), context="lineage_receipt.cumulative_budget")
    for field in _MATCHED_BUDGET_FIELDS:
        _integer(cumulative[field], f"lineage_receipt.cumulative_budget.{field}", minimum=1)
    observed = _mapping(data["observed"], "lineage_receipt.observed")
    _expect_keys(
        observed,
        required={"wall_time_seconds", "training_tokens"},
        context="lineage_receipt.observed",
    )
    for key in ("wall_time_seconds", "training_tokens"):
        _integer(observed[key], f"lineage_receipt.observed.{key}", minimum=0)
    _timestamp(data["verified_at"], "lineage_receipt.verified_at")
    disclosure = _mapping(data["disclosure"], "lineage_receipt.disclosure")
    expected = {
        "contains_checkpoint_paths": False,
        "contains_model_internals": False,
        "contains_training_recipe": False,
    }
    _expect_keys(disclosure, required=set(expected), context="lineage_receipt.disclosure")
    for key, value in expected.items():
        if disclosure[key] is not value:
            raise ExperimentValidationError(f"lineage_receipt.disclosure.{key} must be {value}")
    return {"model_id": model_id, "common_origin_sha256": data["common_origin_sha256"]}


def validate_matched_lineage_receipts(
    spec: Mapping[str, Any], receipts: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Require complete, common-origin, budget-matched trained conditions."""

    validate_comparison_experiment(spec)
    expected_ids = {
        condition["model_id"]
        for condition in spec["conditions"]
        if condition["training_required"]
    }
    by_model: dict[str, Mapping[str, Any]] = {}
    for receipt in receipts:
        summary = validate_lineage_receipt(receipt, spec)
        model_id = str(summary["model_id"])
        if model_id in by_model:
            raise ExperimentValidationError(f"duplicate lineage receipt for {model_id}")
        by_model[model_id] = receipt
    if set(by_model) != expected_ids:
        missing = sorted(expected_ids - set(by_model))
        extra = sorted(set(by_model) - expected_ids)
        raise ExperimentValidationError(f"lineage receipt coverage mismatch: missing={missing}, extra={extra}")
    origins = {receipt["common_origin_sha256"] for receipt in by_model.values()}
    if len(origins) != 1:
        raise ExperimentValidationError("trained conditions do not share one common origin")
    budgets = {
        canonical_json(receipt["cumulative_budget"]) for receipt in by_model.values()
    }
    if len(budgets) != 1:
        raise ExperimentValidationError("trained conditions do not have matched cumulative budgets")
    frozen_budget = spec["assessment"]["budget"]
    if frozen_budget["status"] == "frozen":
        expected_budget = {field: frozen_budget[field] for field in _MATCHED_BUDGET_FIELDS}
        actual_budget = next(iter(by_model.values()))["cumulative_budget"]
        if actual_budget != expected_budget:
            raise ExperimentValidationError("lineage receipts do not match the frozen assessment budget")
    return {
        "receipt_count": len(by_model),
        "common_origin_sha256": next(iter(origins)),
        "matched_budget": next(iter(by_model.values()))["cumulative_budget"],
    }


def validate_developmental_lineage_receipts(
    spec: Mapping[str, Any], receipts: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Validate the complete matched lineage at every developmental rung."""

    validate_comparison_experiment(spec)
    trained_ids = {
        condition["model_id"]
        for condition in spec["conditions"]
        if condition["training_required"]
    }
    level_ordinals = [level["ordinal"] for level in spec["benchmark"]["levels"]]
    by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    for receipt in receipts:
        validate_lineage_receipt(receipt, spec)
        key = (
            str(receipt["model_id"]),
            int(receipt["cumulative_budget"]["target_level_ordinal"]),
        )
        if key in by_key:
            raise ExperimentValidationError(f"duplicate developmental lineage receipt: {key}")
        by_key[key] = receipt
    expected_keys = {
        (model_id, ordinal) for model_id in trained_ids for ordinal in level_ordinals
    }
    if set(by_key) != expected_keys:
        raise ExperimentValidationError("developmental lineage receipts do not cover every model and rung")
    origins = {receipt["common_origin_sha256"] for receipt in by_key.values()}
    if len(origins) != 1:
        raise ExperimentValidationError("developmental lineages do not share one common origin")
    for ordinal in level_ordinals:
        rung_receipts = [by_key[(model_id, ordinal)] for model_id in sorted(trained_ids)]
        budgets = {canonical_json(receipt["cumulative_budget"]) for receipt in rung_receipts}
        if len(budgets) != 1:
            raise ExperimentValidationError(f"trained conditions are not budget-matched at rung {ordinal}")
    for model_id in trained_ids:
        prior: Mapping[str, Any] | None = None
        for ordinal in level_ordinals:
            receipt = by_key[(model_id, ordinal)]
            budget = receipt["cumulative_budget"]
            if ordinal == level_ordinals[0]:
                if receipt["input_checkpoint_sha256"] != receipt["common_origin_sha256"]:
                    raise ExperimentValidationError(
                        f"first developmental receipt does not start at the common origin for {model_id}"
                    )
            elif receipt["input_checkpoint_sha256"] != prior["output_checkpoint_sha256"]:
                raise ExperimentValidationError(
                    f"developmental checkpoint lineage is discontinuous for {model_id} at rung {ordinal}"
                )
            if prior is not None:
                prior_budget = prior["cumulative_budget"]
                for field in ("example_presentations", "optimizer_updates", "time_cap_seconds"):
                    if budget[field] < prior_budget[field]:
                        raise ExperimentValidationError(
                            f"developmental cumulative budget regresses for {model_id} at rung {ordinal}"
                        )
                if budget["context_window_tokens"] != prior_budget["context_window_tokens"]:
                    raise ExperimentValidationError(
                        f"context window changes across developmental rungs for {model_id}"
                    )
            prior = receipt
    final_receipts = [by_key[(model_id, level_ordinals[-1])] for model_id in sorted(trained_ids)]
    final_summary = validate_matched_lineage_receipts(spec, final_receipts)
    return {
        "receipt_count": len(by_key),
        "rung_count": len(level_ordinals),
        "common_origin_sha256": next(iter(origins)),
        "final_matched_budget": final_summary["matched_budget"],
    }


def validate_local_run_plan(
    data: Mapping[str, Any], spec: Mapping[str, Any], *, spec_sha256: str
) -> dict[str, Any]:
    """Validate an ignored local binding file without publishing its paths."""

    validate_comparison_experiment(spec)
    _expect_keys(
        data,
        required={
            "schema_version",
            "experiment_id",
            "spec_sha256",
            "work_directory",
            "curriculum",
            "models",
            "developmental_snapshots",
        },
        context="local_run_plan",
    )
    if data["schema_version"] != LOCAL_RUN_PLAN_SCHEMA_VERSION:
        raise ExperimentValidationError("unsupported local run plan schema")
    if data["experiment_id"] != spec["experiment_id"]:
        raise ExperimentValidationError("local run plan experiment_id mismatch")
    _sha256(data["spec_sha256"], "local_run_plan.spec_sha256")
    if data["spec_sha256"] != spec_sha256:
        raise ExperimentValidationError("local run plan is bound to a different public spec")
    _nonempty(data["work_directory"], "local_run_plan.work_directory")
    curriculum = _mapping(data["curriculum"], "local_run_plan.curriculum")
    _expect_keys(
        curriculum,
        required={"pairs_path", "manifest_path"},
        context="local_run_plan.curriculum",
    )
    for key in ("pairs_path", "manifest_path"):
        _nonempty(curriculum[key], f"local_run_plan.curriculum.{key}")
    bindings = _sequence(data["models"], "local_run_plan.models")
    expected_ids = {condition["model_id"] for condition in spec["conditions"]}
    by_model: dict[str, Mapping[str, Any]] = {}
    for index, raw_binding in enumerate(bindings):
        binding = _mapping(raw_binding, f"local_run_plan.models[{index}]")
        _expect_keys(
            binding,
            required={
                "model_id",
                "adapter_path",
                "adapter_sha256",
                "command",
                "checkpoint_path",
                "checkpoint_sha256",
                "lineage_receipt_path",
            },
            context=f"local_run_plan.models[{index}]",
        )
        model_id = _identifier(binding["model_id"], f"local_run_plan.models[{index}].model_id")
        if model_id in by_model:
            raise ExperimentValidationError(f"duplicate local model binding: {model_id}")
        by_model[model_id] = binding
        for key in ("adapter_path", "checkpoint_path"):
            _nonempty(binding[key], f"local_run_plan.models[{index}].{key}")
        for key in ("adapter_sha256", "checkpoint_sha256"):
            _sha256(binding[key], f"local_run_plan.models[{index}].{key}")
        command = _string_list(binding["command"], f"local_run_plan.models[{index}].command")
        if not command:
            raise ExperimentValidationError("local adapter command must not be empty")
        training_required = next(
            condition["training_required"]
            for condition in spec["conditions"]
            if condition["model_id"] == model_id
        ) if model_id in expected_ids else False
        receipt_path = binding["lineage_receipt_path"]
        if training_required and not isinstance(receipt_path, str):
            raise ExperimentValidationError(f"trained model {model_id} requires lineage_receipt_path")
        if not training_required and receipt_path is not None:
            raise ExperimentValidationError(f"untuned model {model_id} must not have lineage_receipt_path")
    if set(by_model) != expected_ids:
        raise ExperimentValidationError("local model bindings must exactly cover public conditions")
    snapshots = _sequence(
        data["developmental_snapshots"], "local_run_plan.developmental_snapshots"
    )
    snapshot_ids: set[str] = set()
    run_ids: set[str] = set()
    snapshot_keys: set[tuple[str, int]] = set()
    levels_by_ordinal = {
        level["ordinal"]: level["level_id"] for level in spec["benchmark"]["levels"]
    }
    for index, raw_snapshot in enumerate(snapshots):
        snapshot = _mapping(raw_snapshot, f"local_run_plan.developmental_snapshots[{index}]")
        _expect_keys(
            snapshot,
            required={
                "snapshot_id",
                "run_id",
                "model_id",
                "training_rung",
                "training_level_id",
                "checkpoint_path",
                "checkpoint_sha256",
                "lineage_receipt_path",
            },
            context=f"local_run_plan.developmental_snapshots[{index}]",
        )
        snapshot_id = _identifier(snapshot["snapshot_id"], f"snapshots[{index}].snapshot_id")
        run_id = _identifier(snapshot["run_id"], f"snapshots[{index}].run_id")
        model_id = _identifier(snapshot["model_id"], f"snapshots[{index}].model_id")
        if model_id not in expected_ids:
            raise ExperimentValidationError(f"snapshot references unknown model_id: {model_id}")
        if snapshot_id in snapshot_ids or run_id in run_ids:
            raise ExperimentValidationError("developmental snapshot_id and run_id must be unique")
        snapshot_ids.add(snapshot_id)
        run_ids.add(run_id)
        rung = _integer(snapshot["training_rung"], f"snapshots[{index}].training_rung", minimum=0)
        key = (model_id, rung)
        if key in snapshot_keys:
            raise ExperimentValidationError(f"duplicate developmental snapshot key: {key}")
        snapshot_keys.add(key)
        _nonempty(snapshot["checkpoint_path"], f"snapshots[{index}].checkpoint_path")
        _sha256(snapshot["checkpoint_sha256"], f"snapshots[{index}].checkpoint_sha256")
        condition = next(item for item in spec["conditions"] if item["model_id"] == model_id)
        if condition["training_required"]:
            expected_level = levels_by_ordinal.get(rung)
            if expected_level is None or snapshot["training_level_id"] != expected_level:
                raise ExperimentValidationError(
                    f"trained snapshot {snapshot_id} has inconsistent training rung/level"
                )
            if not isinstance(snapshot["lineage_receipt_path"], str):
                raise ExperimentValidationError(f"trained snapshot {snapshot_id} requires a lineage receipt")
        else:
            if rung != 0 or snapshot["training_level_id"] is not None:
                raise ExperimentValidationError("untuned floor requires one rung-0 snapshot")
            if snapshot["lineage_receipt_path"] is not None:
                raise ExperimentValidationError("untuned floor snapshot cannot have a lineage receipt")
    expected_snapshot_keys = set()
    for condition in spec["conditions"]:
        if condition["training_required"]:
            expected_snapshot_keys.update(
                (condition["model_id"], ordinal) for ordinal in levels_by_ordinal
            )
        else:
            expected_snapshot_keys.add((condition["model_id"], 0))
    if snapshot_keys != expected_snapshot_keys:
        raise ExperimentValidationError("developmental snapshots must cover every trained rung plus the untuned floor")
    for model_id, binding in by_model.items():
        final_rung = max(rung for bound_model, rung in snapshot_keys if bound_model == model_id)
        final_snapshot = next(
            snapshot
            for snapshot in snapshots
            if snapshot["model_id"] == model_id and snapshot["training_rung"] == final_rung
        )
        if final_snapshot["checkpoint_sha256"] != binding["checkpoint_sha256"]:
            raise ExperimentValidationError(f"final snapshot does not match model binding for {model_id}")
    return {
        "binding_count": len(by_model),
        "snapshot_count": len(snapshots),
        "model_ids": sorted(by_model),
    }


def preflight_local_run(spec_path: str | Path, plan_path: str | Path) -> dict[str, Any]:
    """Perform a fail-closed readiness check without echoing private paths."""

    spec_path = Path(spec_path)
    plan_path = Path(plan_path)
    spec = _load_json(spec_path)
    plan = _load_json(plan_path)
    summary = validate_comparison_experiment(spec)
    validate_local_run_plan(plan, spec, spec_sha256=sha256_file(spec_path))
    checks: list[dict[str, str]] = []

    def check(name: str, passed: bool, failure: str) -> None:
        checks.append(
            {"name": name, "status": "pass" if passed else "block", "detail": "verified" if passed else failure}
        )

    check("public_spec_ready", summary["status"] == "ready", "public spec is not ready")
    pairs_path = Path(plan["curriculum"]["pairs_path"])
    manifest_path = Path(plan["curriculum"]["manifest_path"])
    check("curriculum_files_present", pairs_path.is_file() and manifest_path.is_file(), "curriculum files are absent")
    if pairs_path.is_file() and manifest_path.is_file():
        manifest = _load_json(manifest_path)
        expected_test = spec["artifacts"]["test_curriculum"]
        curriculum_ok = (
            sha256_file(pairs_path) == manifest.get("artifact", {}).get("sha256")
            and manifest.get("curriculum_id") == expected_test["curriculum_id"]
            and manifest.get("artifact", {}).get("sha256") == expected_test["sha256"]
            and manifest.get("artifact", {}).get("pair_count") == expected_test["pair_count"]
        )
        check("curriculum_binding", curriculum_ok, "curriculum hash or identity mismatch")
        try:
            _validate_curriculum_for_spec(spec, load_pairs(pairs_path), manifest)
        except (ExperimentValidationError, ValueError):
            check(
                "curriculum_semantics",
                False,
                "curriculum ladder, task-family, or flip/hold coverage mismatch",
            )
        else:
            check("curriculum_semantics", True, "")
    receipts: list[Mapping[str, Any]] = []
    model_material_ok = True
    for binding in plan["models"]:
        adapter = Path(binding["adapter_path"])
        checkpoint = Path(binding["checkpoint_path"])
        if not adapter.is_file() or sha256_path(adapter) != binding["adapter_sha256"]:
            model_material_ok = False
        if not checkpoint.exists() or sha256_path(checkpoint) != binding["checkpoint_sha256"]:
            model_material_ok = False
        receipt_path = binding["lineage_receipt_path"]
        if receipt_path is not None:
            receipt_source = Path(receipt_path)
            if not receipt_source.is_file():
                model_material_ok = False
                continue
            receipt = _load_json(receipt_source)
            if receipt.get("output_checkpoint_sha256") != binding["checkpoint_sha256"]:
                model_material_ok = False
            receipts.append(receipt)
    check("model_material", model_material_ok, "adapter, checkpoint, or receipt fingerprint mismatch")
    try:
        validate_matched_lineage_receipts(spec, receipts)
    except ExperimentValidationError:
        check("matched_lineage", False, "lineage receipts are incomplete or unmatched")
    else:
        check("matched_lineage", True, "")
    developmental_receipts: list[Mapping[str, Any]] = []
    developmental_material_ok = True
    for snapshot in plan["developmental_snapshots"]:
        checkpoint = Path(snapshot["checkpoint_path"])
        if not checkpoint.exists() or sha256_path(checkpoint) != snapshot["checkpoint_sha256"]:
            developmental_material_ok = False
        receipt_path = snapshot["lineage_receipt_path"]
        if receipt_path is None:
            continue
        receipt_source = Path(receipt_path)
        if not receipt_source.is_file():
            developmental_material_ok = False
            continue
        receipt = _load_json(receipt_source)
        if receipt.get("output_checkpoint_sha256") != snapshot["checkpoint_sha256"]:
            developmental_material_ok = False
        developmental_receipts.append(receipt)
    check(
        "developmental_material",
        developmental_material_ok,
        "developmental checkpoint or receipt fingerprint mismatch",
    )
    try:
        validate_developmental_lineage_receipts(spec, developmental_receipts)
    except ExperimentValidationError:
        check(
            "developmental_lineage",
            False,
            "developmental receipts are incomplete or unmatched",
        )
    else:
        check("developmental_lineage", True, "")
    return {
        "schema_version": "perturbation-paradigm/PreflightReport/v1",
        "experiment_id": spec["experiment_id"],
        "ok": all(item["status"] == "pass" for item in checks),
        "checks": checks,
    }


def build_inference_requests(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    curriculum_manifest: Mapping[str, Any],
    *,
    model_id: str,
) -> list[dict[str, Any]]:
    """Build answer-free requests consumed by a private model adapter."""

    validate_comparison_experiment(spec)
    condition_ids = {condition["model_id"] for condition in spec["conditions"]}
    if model_id not in condition_ids:
        raise ExperimentValidationError(f"unknown model_id: {model_id}")
    _validate_curriculum_for_spec(spec, pairs, curriculum_manifest)
    evaluation = spec["assessment"]["evaluation"]
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        for side_name, side in (("original", pair.original), ("perturbed", pair.perturbed)):
            rows.append(
                {
                    "schema_version": INFERENCE_REQUEST_SCHEMA_VERSION,
                    "experiment_id": spec["experiment_id"],
                    "curriculum_id": curriculum_manifest["curriculum_id"],
                    "curriculum_sha256": curriculum_manifest["artifact"]["sha256"],
                    "model_id": model_id,
                    "request_id": f"{model_id}.{pair.pair_id}.{side_name}",
                    "pair_id": pair.pair_id,
                    "side": side_name,
                    "prompt": side.prompt,
                    "answer_labels": list(pair.answer_contract.labels),
                    "prediction_mode": evaluation["prediction_mode"],
                    "temperature": evaluation["temperature"],
                }
            )
    return rows


def write_inference_requests(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write canonical request JSONL and return its fingerprint."""

    return _write_jsonl(path, rows, "inference request set")


def load_inference_responses(path: str | Path) -> list[Mapping[str, Any]]:
    """Load and strictly validate mechanism-free adapter responses."""

    rows = _load_jsonl(path)
    seen: set[str] = set()
    for index, row in enumerate(rows):
        _expect_keys(
            row,
            required={"schema_version", "request_id", "output"},
            context=f"responses[{index}]",
        )
        if row["schema_version"] != INFERENCE_RESPONSE_SCHEMA_VERSION:
            raise ExperimentValidationError("unsupported inference response schema")
        request_id = _identifier(row["request_id"], f"responses[{index}].request_id")
        if request_id in seen:
            raise ExperimentValidationError(f"duplicate response request_id: {request_id}")
        seen.add(request_id)
        if not isinstance(row["output"], str):
            raise ExperimentValidationError(f"responses[{index}].output must be a string")
    return rows


def build_pair_results_from_responses(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    curriculum_manifest: Mapping[str, Any],
    *,
    model_id: str,
    run_id: str,
    responses: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Join exact adapter responses to pairs and derive all score fields."""

    requests = build_inference_requests(
        spec, pairs, curriculum_manifest, model_id=model_id
    )
    expected_ids = {row["request_id"] for row in requests}
    by_request: dict[str, str] = {}
    for response in responses:
        request_id = str(response["request_id"])
        if request_id in by_request:
            raise ExperimentValidationError(f"duplicate response request_id: {request_id}")
        by_request[request_id] = str(response["output"])
    if set(by_request) != expected_ids:
        missing = sorted(expected_ids - set(by_request))
        extra = sorted(set(by_request) - expected_ids)
        raise ExperimentValidationError(
            f"response coverage mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        rows.append(
            build_pair_result(
                pair,
                curriculum_id=curriculum_manifest["curriculum_id"],
                curriculum_sha256=curriculum_manifest["artifact"]["sha256"],
                run_id=run_id,
                model_id=model_id,
                original_output=by_request[f"{model_id}.{pair.pair_id}.original"],
                perturbed_output=by_request[f"{model_id}.{pair.pair_id}.perturbed"],
            )
        )
    return rows


def build_result_set_manifest(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    curriculum_manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    results_path: str | Path,
    model_artifact_sha256: Mapping[str, str],
    generated_at: str,
) -> dict[str, Any]:
    """Build the public result-set manifest after completeness validation."""

    validate_comparison_experiment(spec)
    _timestamp(generated_at, "generated_at")
    _validate_curriculum_for_spec(spec, pairs, curriculum_manifest)
    by_pair = {pair.pair_id: pair for pair in pairs}
    condition_ids = {condition["model_id"] for condition in spec["conditions"]}
    expected_keys = {(model_id, pair.pair_id) for model_id in condition_ids for pair in pairs}
    actual_keys: set[tuple[str, str]] = set()
    run_by_model: dict[str, str] = {}
    for row in rows:
        model_id = str(row.get("model_id"))
        pair_id = str(row.get("pair_id"))
        if model_id not in condition_ids or pair_id not in by_pair:
            raise ExperimentValidationError("result row references an unknown model or pair")
        key = (model_id, pair_id)
        if key in actual_keys:
            raise ExperimentValidationError(f"duplicate result key: {key}")
        actual_keys.add(key)
        validate_pair_result(row, by_pair[pair_id])
        prior_run = run_by_model.setdefault(model_id, str(row["run_id"]))
        if prior_run != row["run_id"]:
            raise ExperimentValidationError(f"model {model_id} has multiple run_ids")
    if actual_keys != expected_keys:
        raise ExperimentValidationError("result rows do not completely cover model x pair")
    if set(model_artifact_sha256) != condition_ids:
        raise ExperimentValidationError("model artifact fingerprints must cover every condition")
    for value in model_artifact_sha256.values():
        _sha256(value, "model_artifact_sha256")
    results_path = Path(results_path)
    if not results_path.is_file():
        raise ExperimentValidationError("results artifact must exist before manifest construction")
    evaluation = spec["assessment"]["evaluation"]
    models = []
    runs = []
    for condition in spec["conditions"]:
        model_id = condition["model_id"]
        models.append(
            {
                "model_id": model_id,
                "display_name": condition["display_name"],
                "parameter_count": condition["parameter_count"],
                "training_paradigm": condition["training_paradigm"],
                "custody_status": "verified",
                "artifact_sha256": model_artifact_sha256[model_id],
            }
        )
        runs.append(
            {
                "run_id": run_by_model[model_id],
                "model_id": model_id,
                "prediction_mode": evaluation["prediction_mode"],
                "temperature": evaluation["temperature"],
                "parser_contract": evaluation["parser_contract"],
            }
        )
    return {
        "schema_version": DEMO_RESULT_SET_SCHEMA_VERSION,
        "result_set_id": f"{spec['experiment_id']}.results",
        "generated_at": generated_at,
        "curriculum": {
            "curriculum_id": curriculum_manifest["curriculum_id"],
            "sha256": curriculum_manifest["artifact"]["sha256"],
        },
        "pair_result_contract": PAIR_RESULT_SCHEMA_VERSION,
        "models": models,
        "runs": runs,
        "artifact": {
            "file": results_path.name,
            "sha256": sha256_file(results_path),
            "row_count": len(rows),
        },
        "disclosure": {
            "public_output_only": True,
            "contains_checkpoint_paths": False,
            "contains_model_internals": False,
            "contains_training_recipe": False,
        },
    }


def build_public_developmental_snapshots(
    spec: Mapping[str, Any], plan: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Verify private snapshot bindings and emit a disclosure-safe public index."""

    condition_order = {
        condition["model_id"]: index for index, condition in enumerate(spec["conditions"])
    }
    conditions = {condition["model_id"]: condition for condition in spec["conditions"]}
    budgets_by_rung: dict[int, set[str]] = {}
    snapshots: list[dict[str, Any]] = []
    for binding in plan["developmental_snapshots"]:
        receipt_path = binding["lineage_receipt_path"]
        condition = conditions[binding["model_id"]]
        comparability_status = "not_applicable"
        if receipt_path is not None:
            receipt = _load_json(receipt_path)
            validate_lineage_receipt(receipt, spec)
            if receipt["model_id"] != binding["model_id"]:
                raise ExperimentValidationError("snapshot and lineage receipt model_id mismatch")
            if receipt["output_checkpoint_sha256"] != binding["checkpoint_sha256"]:
                raise ExperimentValidationError("snapshot and lineage receipt checkpoint mismatch")
            if receipt["cumulative_budget"]["target_level_ordinal"] != binding["training_rung"]:
                raise ExperimentValidationError("snapshot and lineage receipt rung mismatch")
            budgets_by_rung.setdefault(binding["training_rung"], set()).add(
                canonical_json(receipt["cumulative_budget"])
            )
            comparability_status = "verified"
        elif condition["training_required"]:
            raise ExperimentValidationError(
                "trained developmental snapshot requires a private lineage receipt"
            )
        snapshots.append(
            {
                "snapshot_id": binding["snapshot_id"],
                "run_id": binding["run_id"],
                "model_id": binding["model_id"],
                "training_rung": binding["training_rung"],
                "training_level_id": binding["training_level_id"],
                "comparability_status": comparability_status,
            }
        )
    for rung, budgets in budgets_by_rung.items():
        if len(budgets) != 1:
            raise ExperimentValidationError(
                f"private developmental budgets are not matched at rung {rung}"
            )
    return sorted(
        snapshots,
        key=lambda row: (condition_order[row["model_id"]], row["training_rung"]),
    )


def build_developmental_result_set_manifest(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    curriculum_manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    snapshots: Sequence[Mapping[str, Any]],
    *,
    results_path: str | Path,
    generated_at: str,
) -> dict[str, Any]:
    """Build a complete public training-rung result manifest."""

    validate_comparison_experiment(spec)
    _validate_curriculum_for_spec(spec, pairs, curriculum_manifest)
    _timestamp(generated_at, "generated_at")
    conditions = {condition["model_id"]: condition for condition in spec["conditions"]}
    pairs_by_id = {pair.pair_id: pair for pair in pairs}
    by_run: dict[str, Mapping[str, Any]] = {}
    snapshot_ids: set[str] = set()
    snapshot_keys: set[tuple[str, int]] = set()
    for snapshot in snapshots:
        _expect_keys(
            snapshot,
            required={
                "snapshot_id",
                "run_id",
                "model_id",
                "training_rung",
                "training_level_id",
                "comparability_status",
            },
            context="developmental_snapshot",
        )
        snapshot_id = _identifier(snapshot["snapshot_id"], "snapshot.snapshot_id")
        run_id = _identifier(snapshot["run_id"], "snapshot.run_id")
        model_id = _identifier(snapshot["model_id"], "snapshot.model_id")
        if snapshot_id in snapshot_ids or run_id in by_run:
            raise ExperimentValidationError("developmental snapshot and run identifiers must be unique")
        if model_id not in conditions:
            raise ExperimentValidationError("developmental snapshot references an unknown model")
        rung = _integer(snapshot["training_rung"], "snapshot.training_rung", minimum=0)
        snapshot_key = (model_id, rung)
        if snapshot_key in snapshot_keys:
            raise ExperimentValidationError("developmental model and rung must be unique")
        snapshot_keys.add(snapshot_key)
        snapshot_ids.add(snapshot_id)
        by_run[run_id] = snapshot
        if conditions[model_id]["training_required"]:
            expected_level = next(
                (level["level_id"] for level in spec["benchmark"]["levels"] if level["ordinal"] == rung),
                None,
            )
            if snapshot["training_level_id"] != expected_level:
                raise ExperimentValidationError("trained developmental snapshot has an invalid rung")
            if snapshot["comparability_status"] != "verified":
                raise ExperimentValidationError(
                    "trained developmental snapshot must have verified comparability"
                )
        elif (
            rung != 0
            or snapshot["training_level_id"] is not None
            or snapshot["comparability_status"] != "not_applicable"
        ):
            raise ExperimentValidationError("untuned developmental snapshot must be rung zero")

    level_ordinals = [level["ordinal"] for level in spec["benchmark"]["levels"]]
    expected_snapshot_keys = {
        (model_id, ordinal)
        for model_id, condition in conditions.items()
        for ordinal in (level_ordinals if condition["training_required"] else [0])
    }
    if snapshot_keys != expected_snapshot_keys:
        raise ExperimentValidationError(
            "developmental snapshot index does not cover every trained rung plus the untuned floor"
        )
    expected_keys = {(run_id, pair.pair_id) for run_id in by_run for pair in pairs}
    actual_keys: set[tuple[str, str]] = set()
    for row in rows:
        run_id = str(row.get("run_id"))
        pair_id = str(row.get("pair_id"))
        snapshot = by_run.get(run_id)
        if snapshot is None or pair_id not in pairs_by_id:
            raise ExperimentValidationError("developmental result references an unknown run or pair")
        if row.get("model_id") != snapshot["model_id"]:
            raise ExperimentValidationError("developmental result model does not match its snapshot")
        key = (run_id, pair_id)
        if key in actual_keys:
            raise ExperimentValidationError(f"duplicate developmental result key: {key}")
        actual_keys.add(key)
        validate_pair_result(row, pairs_by_id[pair_id])
    if actual_keys != expected_keys:
        raise ExperimentValidationError("developmental results do not cover every snapshot x pair")

    results_path = Path(results_path)
    if not results_path.is_file():
        raise ExperimentValidationError("developmental results artifact must exist before manifest construction")
    return {
        "schema_version": DEVELOPMENTAL_RESULT_SET_SCHEMA_VERSION,
        "result_set_id": f"{spec['experiment_id']}.developmental-results",
        "generated_at": generated_at,
        "experiment_id": spec["experiment_id"],
        "curriculum": {
            "curriculum_id": curriculum_manifest["curriculum_id"],
            "sha256": curriculum_manifest["artifact"]["sha256"],
        },
        "pair_result_contract": PAIR_RESULT_SCHEMA_VERSION,
        "conditions": [
            {
                "model_id": condition["model_id"],
                "display_name": condition["display_name"],
                "parameter_count": condition["parameter_count"],
                "training_paradigm": condition["training_paradigm"],
            }
            for condition in spec["conditions"]
        ],
        "snapshots": list(snapshots),
        "artifact": {
            "file": results_path.name,
            "sha256": sha256_file(results_path),
            "row_count": len(rows),
        },
        "disclosure": {
            "public_output_only": True,
            "contains_checkpoint_paths": False,
            "contains_model_internals": False,
            "contains_training_recipe": False,
        },
    }


def build_demo_bundle_from_results(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    curriculum_manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    result_set_manifest: Mapping[str, Any],
    *,
    generated_at: str,
) -> dict[str, Any]:
    """Aggregate immutable pair results into the public chart projection."""

    validate_comparison_experiment(spec)
    _validate_curriculum_for_spec(spec, pairs, curriculum_manifest)
    _timestamp(generated_at, "generated_at")
    pairs_by_id = {pair.pair_id: pair for pair in pairs}
    level_by_pair: dict[str, Mapping[str, Any]] = {}
    for level in curriculum_manifest["levels"]:
        for pair_id in level["pair_ids"]:
            level_by_pair[pair_id] = level
    rows_by_model_level: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        pair_id = str(row["pair_id"])
        validate_pair_result(row, pairs_by_id[pair_id])
        level = level_by_pair[pair_id]
        rows_by_model_level.setdefault((str(row["model_id"]), str(level["level_id"])), []).append(row)
    report_sha = result_set_manifest["artifact"]["sha256"]
    series: list[dict[str, Any]] = []
    for condition in spec["conditions"]:
        model_id = condition["model_id"]
        for metric in _PRIMARY_METRICS:
            for task_family in [None, *spec["benchmark"]["task_families"]]:
                points: list[dict[str, Any]] = []
                for level in curriculum_manifest["levels"]:
                    level_rows = rows_by_model_level.get((model_id, level["level_id"]), [])
                    if task_family is not None:
                        level_rows = [
                            row
                            for row in level_rows
                            if pairs_by_id[str(row["pair_id"])].ext["x-demo-task-type"]
                            == task_family
                        ]
                    if metric == "original_accuracy":
                        selected = level_rows
                        successes = sum(bool(row["original"]["correct"]) for row in selected)
                    elif metric == "strict_flip_rate":
                        selected = [row for row in level_rows if row["expected_behavior"] == "flip"]
                        successes = sum(bool(row["strict_flip_success"]) for row in selected)
                    else:
                        selected = [row for row in level_rows if row["expected_behavior"] == "hold"]
                        successes = sum(bool(row["hold_success"]) for row in selected)
                    if not selected:
                        raise ExperimentValidationError(
                            f"level {level['level_id']} has no rows for metric {metric} and family {task_family}"
                        )
                    run_ids = {str(row["run_id"]) for row in selected}
                    if len(run_ids) != 1:
                        raise ExperimentValidationError("aggregate point spans multiple run_ids")
                    points.append(
                        {
                            "level": level["display_name"],
                            "ordinal": level["ordinal"],
                            "n": len(selected),
                            "value": successes / len(selected),
                            "difficulty": level["difficulty"],
                            "evidence": {
                                "status": "current_reproduction",
                                "report_sha256": report_sha,
                                "report_schema": DEMO_RESULT_SET_SCHEMA_VERSION,
                                "run_id": next(iter(run_ids)),
                            },
                        }
                    )
                series.append(
                    {
                        "model_id": model_id,
                        "metric": metric,
                        **({"task_family": task_family} if task_family is not None else {}),
                        "points": points,
                    }
                )
    models_by_id = {model["model_id"]: model for model in result_set_manifest["models"]}
    bundle = {
        "schema_version": DEMO_SCHEMA_VERSION,
        "bundle_id": f"{spec['experiment_id']}.bundle",
        "title": spec["title"],
        "generated_at": generated_at,
        "benchmark": {
            "benchmark_id": spec["benchmark"]["benchmark_id"],
            "display_name": spec["benchmark"]["display_name"],
            "scope": "public",
            "license": spec["benchmark"]["license"],
            "citation": spec["benchmark"]["citation"],
            "artifact_sha256": curriculum_manifest["artifact"]["sha256"],
        },
        "protocol": {
            "protocol_id": spec["experiment_id"],
            "pair_contract": curriculum_manifest["pair_contract"],
            "metric_contract": PAIR_RESULT_SCHEMA_VERSION,
            "prediction_mode": spec["assessment"]["evaluation"]["prediction_mode"],
            "sample_strategy": curriculum_manifest["selection"]["strategy"],
            "temperature": spec["assessment"]["evaluation"]["temperature"],
            **(
                {"sample_seed": curriculum_manifest["selection"]["seed"]}
                if curriculum_manifest["selection"]["seed"] is not None
                else {}
            ),
        },
        "models": [models_by_id[condition["model_id"]] for condition in spec["conditions"]],
        "series": series,
        "disclosure": {
            "public_output_only": True,
            "contains_checkpoint_paths": False,
            "contains_model_internals": False,
            "contains_training_recipe": False,
        },
    }
    validate_demo_bundle(bundle)
    return bundle


def experiment_main(argv: list[str] | None = None) -> None:
    """CLI for public validation, local preflight, inference, and packaging."""

    parser = argparse.ArgumentParser(prog="pp-experiment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("spec")

    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--spec", required=True)
    preflight_parser.add_argument("--local-plan", required=True)

    requests_parser = subparsers.add_parser("build-requests")
    requests_parser.add_argument("--spec", required=True)
    requests_parser.add_argument("--pairs", required=True)
    requests_parser.add_argument("--curriculum-manifest", required=True)
    requests_parser.add_argument("--model-id", required=True)
    requests_parser.add_argument("--output", required=True)

    import_parser = subparsers.add_parser("import-results")
    import_parser.add_argument("--spec", required=True)
    import_parser.add_argument("--pairs", required=True)
    import_parser.add_argument("--curriculum-manifest", required=True)
    import_parser.add_argument("--model-id", required=True)
    import_parser.add_argument("--run-id", required=True)
    import_parser.add_argument("--responses", required=True)
    import_parser.add_argument("--output", required=True)

    run_parser = subparsers.add_parser("run-model")
    run_parser.add_argument("--spec", required=True)
    run_parser.add_argument("--local-plan", required=True)
    run_parser.add_argument("--model-id", required=True)
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--timeout-seconds", type=int, default=0)

    snapshot_parser = subparsers.add_parser("run-snapshot")
    snapshot_parser.add_argument("--spec", required=True)
    snapshot_parser.add_argument("--local-plan", required=True)
    snapshot_parser.add_argument("--snapshot-id", required=True)
    snapshot_parser.add_argument("--timeout-seconds", type=int, default=0)

    package_parser = subparsers.add_parser("package")
    package_parser.add_argument("--spec", required=True)
    package_parser.add_argument("--local-plan", required=True)
    package_parser.add_argument("--results", nargs="+", required=True)
    package_parser.add_argument("--output-directory", required=True)

    developmental_parser = subparsers.add_parser("package-developmental")
    developmental_parser.add_argument("--spec", required=True)
    developmental_parser.add_argument("--local-plan", required=True)
    developmental_parser.add_argument("--results", nargs="+", required=True)
    developmental_parser.add_argument("--output-directory", required=True)

    curriculum_parser = subparsers.add_parser("build-minibench-curriculum")
    curriculum_parser.add_argument("--spec", required=True)
    curriculum_parser.add_argument("--mini-bench-path", required=True)
    curriculum_parser.add_argument("--pairs", required=True)
    curriculum_parser.add_argument("--manifest", required=True)
    curriculum_parser.add_argument("--candidate-directory", required=True)
    curriculum_parser.add_argument("--sample-seed", type=int, required=True)
    curriculum_parser.add_argument("--candidate-rows-per-level", type=int, default=1500)

    args = parser.parse_args(argv)
    if args.command == "validate":
        summary = validate_comparison_experiment(_load_json(args.spec))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    if args.command == "preflight":
        report = preflight_local_run(args.spec, args.local_plan)
        print(json.dumps(report, indent=2, sort_keys=True))
        if not report["ok"]:
            raise SystemExit(2)
        return
    if args.command == "build-minibench-curriculum":
        from .minibench_demo import build_minibench_curriculum

        spec = _load_json(args.spec)
        validate_comparison_experiment(spec)
        result = build_minibench_curriculum(
            spec,
            mini_bench_path=args.mini_bench_path,
            pairs_path=args.pairs,
            manifest_path=args.manifest,
            candidate_directory=args.candidate_directory,
            sample_seed=args.sample_seed,
            candidate_rows_per_level=args.candidate_rows_per_level,
        )
        print(
            json.dumps(
                {
                    "pair_count": len(result["pairs"]),
                    "sha256": result["manifest"]["artifact"]["sha256"],
                    "sample_seed": args.sample_seed,
                },
                sort_keys=True,
            )
        )
        return

    spec = _load_json(args.spec)
    pairs = load_pairs(args.pairs) if hasattr(args, "pairs") else []
    curriculum_manifest = (
        _load_json(args.curriculum_manifest) if hasattr(args, "curriculum_manifest") else {}
    )
    if args.command == "build-requests":
        rows = build_inference_requests(spec, pairs, curriculum_manifest, model_id=args.model_id)
        digest = write_inference_requests(args.output, rows)
        print(json.dumps({"request_count": len(rows), "sha256": digest}, sort_keys=True))
        return
    if args.command == "import-results":
        responses = load_inference_responses(args.responses)
        rows = build_pair_results_from_responses(
            spec,
            pairs,
            curriculum_manifest,
            model_id=args.model_id,
            run_id=args.run_id,
            responses=responses,
        )
        digest = write_pair_results(args.output, rows)
        print(json.dumps({"row_count": len(rows), "sha256": digest}, sort_keys=True))
        return
    if args.command == "run-model":
        _run_model(args.spec, args.local_plan, args.model_id, args.run_id, args.timeout_seconds)
        return
    if args.command == "run-snapshot":
        _run_snapshot(args.spec, args.local_plan, args.snapshot_id, args.timeout_seconds)
        return
    if args.command == "package":
        _package_results(args.spec, args.local_plan, args.results, args.output_directory)
        return
    if args.command == "package-developmental":
        _package_developmental_results(
            args.spec, args.local_plan, args.results, args.output_directory
        )
        return
    raise AssertionError("unreachable")


def _run_model(
    spec_path: str | Path,
    plan_path: str | Path,
    model_id: str,
    run_id: str,
    timeout_seconds: int,
) -> None:
    report = preflight_local_run(spec_path, plan_path)
    if not report["ok"]:
        raise ExperimentValidationError("local run preflight is not green")
    spec = _load_json(spec_path)
    plan = _load_json(plan_path)
    binding = next((item for item in plan["models"] if item["model_id"] == model_id), None)
    if binding is None:
        raise ExperimentValidationError(f"unknown local model binding: {model_id}")
    _execute_adapter(
        spec,
        plan,
        binding,
        checkpoint_path=binding["checkpoint_path"],
        run_id=run_id,
        timeout_seconds=timeout_seconds,
    )


def _run_snapshot(
    spec_path: str | Path,
    plan_path: str | Path,
    snapshot_id: str,
    timeout_seconds: int,
) -> None:
    report = preflight_local_run(spec_path, plan_path)
    if not report["ok"]:
        raise ExperimentValidationError("local run preflight is not green")
    spec = _load_json(spec_path)
    plan = _load_json(plan_path)
    snapshot = next(
        (
            item
            for item in plan["developmental_snapshots"]
            if item["snapshot_id"] == snapshot_id
        ),
        None,
    )
    if snapshot is None:
        raise ExperimentValidationError(f"unknown developmental snapshot: {snapshot_id}")
    binding = next(
        item for item in plan["models"] if item["model_id"] == snapshot["model_id"]
    )
    _execute_adapter(
        spec,
        plan,
        binding,
        checkpoint_path=snapshot["checkpoint_path"],
        run_id=snapshot["run_id"],
        timeout_seconds=timeout_seconds,
    )


def _execute_adapter(
    spec: Mapping[str, Any],
    plan: Mapping[str, Any],
    binding: Mapping[str, Any],
    *,
    checkpoint_path: str | Path,
    run_id: str,
    timeout_seconds: int,
) -> None:
    model_id = str(binding["model_id"])
    pairs_path = Path(plan["curriculum"]["pairs_path"])
    manifest_path = Path(plan["curriculum"]["manifest_path"])
    pairs = load_pairs(pairs_path)
    manifest = _load_json(manifest_path)
    work_dir = Path(plan["work_directory"]) / model_id / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    requests_path = work_dir / "requests.jsonl"
    responses_path = work_dir / "responses.jsonl"
    results_path = work_dir / "pair-results.jsonl"
    requests = build_inference_requests(spec, pairs, manifest, model_id=model_id)
    write_inference_requests(requests_path, requests)
    command = [
        *binding["command"],
        "--requests",
        str(requests_path),
        "--responses",
        str(responses_path),
        "--model-id",
        model_id,
        "--checkpoint",
        str(checkpoint_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_seconds or None,
        check=False,
    )
    (work_dir / "adapter.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (work_dir / "adapter.stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise ExperimentValidationError(
            f"private adapter exited with status {completed.returncode}; inspect private run logs"
        )
    responses = load_inference_responses(responses_path)
    rows = build_pair_results_from_responses(
        spec,
        pairs,
        manifest,
        model_id=model_id,
        run_id=run_id,
        responses=responses,
    )
    digest = write_pair_results(results_path, rows)
    print(json.dumps({"model_id": model_id, "row_count": len(rows), "sha256": digest}, sort_keys=True))


def _package_results(
    spec_path: str | Path,
    plan_path: str | Path,
    result_paths: Sequence[str | Path],
    output_directory: str | Path,
) -> None:
    report = preflight_local_run(spec_path, plan_path)
    if not report["ok"]:
        raise ExperimentValidationError("local run preflight is not green")
    spec = _load_json(spec_path)
    plan = _load_json(plan_path)
    pairs = load_pairs(plan["curriculum"]["pairs_path"])
    curriculum_manifest = _load_json(plan["curriculum"]["manifest_path"])
    rows: list[Mapping[str, Any]] = []
    for result_path in result_paths:
        rows.extend(load_pair_results(result_path))
    final_run_by_model: dict[str, str] = {}
    for condition in spec["conditions"]:
        model_snapshots = [
            snapshot
            for snapshot in plan["developmental_snapshots"]
            if snapshot["model_id"] == condition["model_id"]
        ]
        final_snapshot = max(model_snapshots, key=lambda item: item["training_rung"])
        final_run_by_model[condition["model_id"]] = final_snapshot["run_id"]
    if any(
        row["run_id"] != final_run_by_model.get(str(row["model_id"])) for row in rows
    ):
        raise ExperimentValidationError(
            "final package must use the final developmental snapshot run for every model"
        )
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_curriculum_packet(
        plan["curriculum"]["pairs_path"], curriculum_manifest, output_dir
    )
    pair_results_path = output_dir / "pair-results.jsonl"
    write_pair_results(pair_results_path, rows)
    model_hashes = {item["model_id"]: item["checkpoint_sha256"] for item in plan["models"]}
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    result_set = build_result_set_manifest(
        spec,
        pairs,
        curriculum_manifest,
        rows,
        results_path=pair_results_path,
        model_artifact_sha256=model_hashes,
        generated_at=generated_at,
    )
    result_manifest_path = output_dir / "pair-results.manifest.json"
    result_manifest_path.write_text(
        json.dumps(result_set, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    bundle = build_demo_bundle_from_results(
        spec,
        pairs,
        curriculum_manifest,
        rows,
        result_set,
        generated_at=generated_at,
    )
    bundle_path = output_dir / "demo-bundle.json"
    bundle_manifest_path = output_dir / "demo-bundle.manifest.json"
    write_demo_bundle(bundle, output_path=bundle_path, manifest_path=bundle_manifest_path)
    print(
        json.dumps(
            {
                "pair_result_count": len(rows),
                "pair_results_sha256": result_set["artifact"]["sha256"],
                "demo_bundle_sha256": sha256_file(bundle_path),
            },
            sort_keys=True,
        )
    )


def _package_developmental_results(
    spec_path: str | Path,
    plan_path: str | Path,
    result_paths: Sequence[str | Path],
    output_directory: str | Path,
) -> None:
    report = preflight_local_run(spec_path, plan_path)
    if not report["ok"]:
        raise ExperimentValidationError("local run preflight is not green")
    spec = _load_json(spec_path)
    plan = _load_json(plan_path)
    pairs = load_pairs(plan["curriculum"]["pairs_path"])
    curriculum_manifest = _load_json(plan["curriculum"]["manifest_path"])
    rows: list[Mapping[str, Any]] = []
    for result_path in result_paths:
        rows.extend(load_pair_results(result_path))
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_curriculum_packet(
        plan["curriculum"]["pairs_path"], curriculum_manifest, output_dir
    )
    results_path = output_dir / "developmental-results.jsonl"
    write_pair_results(results_path, rows)
    snapshots = build_public_developmental_snapshots(spec, plan)
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    manifest = build_developmental_result_set_manifest(
        spec,
        pairs,
        curriculum_manifest,
        rows,
        snapshots,
        results_path=results_path,
        generated_at=generated_at,
    )
    manifest_path = output_dir / "developmental-results.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "snapshot_count": len(snapshots),
                "pair_result_count": len(rows),
                "developmental_results_sha256": manifest["artifact"]["sha256"],
            },
            sort_keys=True,
        )
    )


def _write_curriculum_packet(
    source_pairs_path: str | Path,
    curriculum_manifest: Mapping[str, Any],
    output_dir: Path,
) -> None:
    """Copy the frozen public curriculum with packet-local filenames."""

    source = Path(source_pairs_path)
    target = output_dir / "test-curriculum.jsonl"
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    if sha256_file(target) != curriculum_manifest["artifact"]["sha256"]:
        raise ExperimentValidationError("copied curriculum fingerprint mismatch")
    public_manifest = json.loads(json.dumps(curriculum_manifest))
    public_manifest["artifact"]["file"] = target.name
    (output_dir / "test-curriculum.manifest.json").write_text(
        json.dumps(public_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_curriculum_for_spec(
    spec: Mapping[str, Any],
    pairs: Sequence[PairRecord],
    manifest: Mapping[str, Any],
) -> None:
    expected = spec["artifacts"]["test_curriculum"]
    if expected["status"] != "frozen":
        raise ExperimentValidationError("test curriculum is not frozen in the public spec")
    if manifest.get("curriculum_id") != expected["curriculum_id"]:
        raise ExperimentValidationError("curriculum_id does not match public spec")
    artifact = _mapping(manifest.get("artifact"), "curriculum_manifest.artifact")
    if artifact.get("sha256") != expected["sha256"]:
        raise ExperimentValidationError("curriculum sha256 does not match public spec")
    if artifact.get("pair_count") != expected["pair_count"] or len(pairs) != expected["pair_count"]:
        raise ExperimentValidationError("curriculum pair count does not match public spec")
    spec_levels = spec["benchmark"]["levels"]
    manifest_levels = manifest.get("levels", [])
    if [level.get("level_id") for level in manifest_levels] != [level["level_id"] for level in spec_levels]:
        raise ExperimentValidationError("curriculum levels do not match the public difficulty ladder")
    for spec_level, manifest_level in zip(spec_levels, manifest_levels, strict=True):
        actual_difficulty = manifest_level.get("difficulty", {})
        difficulty_within_level = (
            actual_difficulty.get("hops_min", -1) >= spec_level["hops_min"]
            and actual_difficulty.get("hops_max", -1) <= spec_level["hops_max"]
            and actual_difficulty.get("distractors_min", -1) >= spec_level["distractors_min"]
            and actual_difficulty.get("distractors_max", -1) <= spec_level["distractors_max"]
        )
        if not difficulty_within_level:
            raise ExperimentValidationError(
                f"curriculum difficulty falls outside public level {spec_level['level_id']}"
            )
    manifest_ids = [pair_id for level in manifest.get("levels", []) for pair_id in level.get("pair_ids", [])]
    pair_ids = [pair.pair_id for pair in pairs]
    if manifest_ids != pair_ids:
        raise ExperimentValidationError("curriculum manifest order does not match PairRecord order")
    required_families = set(spec["benchmark"]["task_families"])
    pairs_by_id = {pair.pair_id: pair for pair in pairs}
    for level in manifest_levels:
        level_pairs = [pairs_by_id[pair_id] for pair_id in level["pair_ids"]]
        actual_families = {str(pair.ext["x-demo-task-type"]) for pair in level_pairs}
        if actual_families != required_families:
            raise ExperimentValidationError(
                f"curriculum level {level['level_id']} is not balanced across all task families"
            )
        expected_behaviors = {"flip"}
        if spec["assessment"]["sample_design"][
            "hold_pairs_per_task_family_per_level"
        ]:
            expected_behaviors.add("hold")
        for family in required_families:
            behaviors = {
                pair.expected_behavior
                for pair in level_pairs
                if pair.ext["x-demo-task-type"] == family
            }
            if behaviors != expected_behaviors:
                raise ExperimentValidationError(
                    f"curriculum level {level['level_id']} family {family} has the wrong perturbation coverage"
                )
        family_behavior_counts = Counter(
            (str(pair.ext["x-demo-task-type"]), pair.expected_behavior)
            for pair in level_pairs
        )
        for behavior in sorted(expected_behaviors):
            counts = {
                family_behavior_counts[(family, behavior)] for family in required_families
            }
            if len(counts) != 1:
                raise ExperimentValidationError(
                    f"curriculum level {level['level_id']} is not count-balanced across families for {behavior} rows"
                )


def _write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]], context: str) -> str:
    if not rows:
        raise ExperimentValidationError(f"{context} must not be empty")
    rendered = "".join(canonical_json(row) + "\n" for row in rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _load_json(path: str | Path) -> Mapping[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentValidationError(f"could not load JSON artifact: {Path(path).name}") from exc
    return _mapping(data, Path(path).name)


def _load_jsonl(path: str | Path) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExperimentValidationError(f"invalid JSONL at line {line_number}") from exc
            rows.append(_mapping(row, f"row {line_number}"))
    if not rows:
        raise ExperimentValidationError("JSONL artifact must not be empty")
    return rows


def _expect_keys(data: Mapping[str, Any], *, required: set[str], context: str) -> None:
    missing = sorted(required - set(data))
    unknown = sorted(set(data) - required)
    if missing:
        raise ExperimentValidationError(f"{context} missing required keys: {missing}")
    if unknown:
        raise ExperimentValidationError(f"{context} has unknown keys: {unknown}")


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ExperimentValidationError(f"{context} must be an object")
    return value


def _sequence(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ExperimentValidationError(f"{context} must be an array")
    return value


def _string_list(value: Any, context: str) -> list[str]:
    items = _sequence(value, context)
    for index, item in enumerate(items):
        _nonempty(item, f"{context}[{index}]")
    return list(items)


def _nonempty(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExperimentValidationError(f"{context} must be a non-empty string")
    return value


def _identifier(value: Any, context: str) -> str:
    rendered = _nonempty(value, context)
    if not all(character.isalnum() or character in "._-" for character in rendered):
        raise ExperimentValidationError(f"{context} must be a stable identifier")
    if not rendered[0].isalnum():
        raise ExperimentValidationError(f"{context} must be a stable identifier")
    return rendered


def _sha256(value: Any, context: str) -> str:
    rendered = _nonempty(value, context)
    if len(rendered) != 71 or not rendered.startswith("sha256:"):
        raise ExperimentValidationError(f"{context} must be sha256:<64 lowercase hex>")
    try:
        int(rendered[7:], 16)
    except ValueError as exc:
        raise ExperimentValidationError(f"{context} must be sha256:<64 lowercase hex>") from exc
    if rendered[7:] != rendered[7:].lower():
        raise ExperimentValidationError(f"{context} must be sha256:<64 lowercase hex>")
    return rendered


def _choice(value: Any, allowed: frozenset[str], context: str) -> str:
    rendered = _nonempty(value, context)
    if rendered not in allowed:
        raise ExperimentValidationError(f"{context} must be one of {sorted(allowed)}")
    return rendered


def _integer(value: Any, context: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ExperimentValidationError(f"{context} must be an integer >= {minimum}")
    return value


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExperimentValidationError(f"{context} must be numeric")
    return float(value)


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ExperimentValidationError(f"{context} must be a boolean")
    return value


def _timestamp(value: Any, context: str) -> str:
    rendered = _nonempty(value, context)
    try:
        parsed = datetime.fromisoformat(rendered.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ExperimentValidationError(f"{context} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ExperimentValidationError(f"{context} must include a timezone")
    return rendered


if __name__ == "__main__":
    experiment_main()
