"""Dataset loading and validation for the Coconut curriculum track.

This module is stdlib-only by design. It validates canonical jsonl records
against the repo schema and returns typed example objects plus a dataset
summary that is useful for quick inspection and governance checks.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


ALLOWED_SPLITS = frozenset({"train", "val", "test"})
REQUIRED_TOP_LEVEL_FIELDS = (
    "example_id",
    "split",
    "task",
    "question",
    "steps",
    "answer",
    "curriculum",
    "provenance",
)
REQUIRED_PROVENANCE_FIELDS = (
    "source_type",
    "source_name",
    "source_split",
    "source_record_id",
    "license",
    "created_at",
    "created_by",
    "annotator",
    "confidence",
)


class DatasetValidationError(ValueError):
    """Raised when a Coconut dataset record violates the expected schema."""


@dataclass(frozen=True)
class CurriculumMetadata:
    max_latent_stage: int
    pad_latent_to_max: bool
    recommended_c_thought: int
    stage_hint: str | None = None


@dataclass(frozen=True)
class Provenance:
    source_type: str
    source_name: str
    source_split: str
    source_record_id: str
    license: str
    created_at: str
    created_by: str
    annotator: str
    confidence: float
    session_id: str | None = None
    message_ids: tuple[str, ...] = ()
    topic_id: str | None = None
    well_id: str | None = None
    retrieval_context_id: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class CoconutExample:
    example_id: str
    split: str
    task: str
    question: str
    steps: tuple[str, ...]
    answer: str
    curriculum: CurriculumMetadata
    provenance: Provenance
    benchmark_metadata: Mapping[str, Any] | None = None
    perturbation: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class LoadedCoconutDataset:
    path: Path
    examples: tuple[CoconutExample, ...]
    summary: dict[str, Any]


def load_coconut_jsonl(
    path: str | Path,
    *,
    expected_split: str | None = None,
) -> LoadedCoconutDataset:
    """Load and validate a Coconut-style jsonl dataset."""

    dataset_path = Path(path)
    normalized_expected_split = _normalize_expected_split(expected_split)

    examples: list[CoconutExample] = []
    seen_example_ids: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    _error_prefix(dataset_path, line_number)
                    + f"invalid JSON: {exc.msg}"
                ) from exc

            example = validate_coconut_record(
                record,
                path=dataset_path,
                line_number=line_number,
                expected_split=normalized_expected_split,
                seen_example_ids=seen_example_ids,
            )
            seen_example_ids.add(example.example_id)
            examples.append(example)

    summary = summarize_coconut_dataset(examples, path=dataset_path)
    return LoadedCoconutDataset(
        path=dataset_path,
        examples=tuple(examples),
        summary=summary,
    )


def iter_coconut_jsonl(
    path: str | Path,
    *,
    expected_split: str | None = None,
) -> Iterable[CoconutExample]:
    """Yield validated examples one at a time from a Coconut jsonl file."""

    dataset = load_coconut_jsonl(path, expected_split=expected_split)
    return iter(dataset.examples)


def validate_coconut_record(
    record: Mapping[str, Any],
    *,
    path: str | Path = "<memory>",
    line_number: int = 1,
    expected_split: str | None = None,
    seen_example_ids: set[str] | None = None,
) -> CoconutExample:
    """Validate one Coconut record and return a typed example object."""

    dataset_path = Path(path)
    if not isinstance(record, Mapping):
        raise DatasetValidationError(
            _error_prefix(dataset_path, line_number) + "record must be a JSON object"
        )

    _require_fields(record, REQUIRED_TOP_LEVEL_FIELDS, dataset_path, line_number)

    example_id = _require_non_empty_string(
        record["example_id"], "example_id", dataset_path, line_number
    )
    if seen_example_ids is not None and example_id in seen_example_ids:
        raise DatasetValidationError(
            _error_prefix(dataset_path, line_number)
            + f"duplicate example_id {example_id!r}"
        )

    split = _require_non_empty_string(record["split"], "split", dataset_path, line_number)
    if split not in ALLOWED_SPLITS:
        raise DatasetValidationError(
            _error_prefix(dataset_path, line_number)
            + f"split must be one of {sorted(ALLOWED_SPLITS)}, got {split!r}"
        )
    if expected_split is not None and split != expected_split:
        raise DatasetValidationError(
            _error_prefix(dataset_path, line_number)
            + f"record split {split!r} does not match expected split {expected_split!r}"
        )

    task = _require_non_empty_string(record["task"], "task", dataset_path, line_number)
    question = _require_non_empty_string(
        record["question"], "question", dataset_path, line_number
    )
    answer = _require_non_empty_string(record["answer"], "answer", dataset_path, line_number)
    steps = _validate_steps(record["steps"], dataset_path, line_number)
    curriculum = _validate_curriculum(record["curriculum"], steps, dataset_path, line_number)
    benchmark_metadata = _optional_json_mapping(
        record.get("benchmark_metadata"),
        "benchmark_metadata",
        dataset_path,
        line_number,
    )
    perturbation = _optional_json_mapping(
        record.get("perturbation"),
        "perturbation",
        dataset_path,
        line_number,
    )
    provenance = _validate_provenance(record["provenance"], dataset_path, line_number)

    return CoconutExample(
        example_id=example_id,
        split=split,
        task=task,
        question=question,
        steps=steps,
        answer=answer,
        curriculum=curriculum,
        provenance=provenance,
        benchmark_metadata=benchmark_metadata,
        perturbation=perturbation,
    )


def summarize_coconut_dataset(
    examples: Sequence[CoconutExample],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a compact summary dictionary for a validated Coconut dataset."""

    split_counts = Counter(example.split for example in examples)
    task_counts = Counter(example.task for example in examples)
    source_counts = Counter(example.provenance.source_name for example in examples)
    source_type_counts = Counter(example.provenance.source_type for example in examples)
    c_thought_counts = Counter(
        example.curriculum.recommended_c_thought for example in examples
    )

    step_counts = [len(example.steps) for example in examples]
    max_latent_stages = [example.curriculum.max_latent_stage for example in examples]
    session_linked_examples = sum(
        1
        for example in examples
        if example.provenance.session_id is not None or example.provenance.message_ids
    )

    summary: dict[str, Any] = {
        "path": str(path) if path is not None else None,
        "num_examples": len(examples),
        "splits": dict(sorted(split_counts.items())),
        "tasks": dict(sorted(task_counts.items())),
        "source_names": dict(sorted(source_counts.items())),
        "source_types": dict(sorted(source_type_counts.items())),
        "recommended_c_thought": dict(sorted(c_thought_counts.items())),
        "session_linked_examples": session_linked_examples,
    }

    if not examples:
        summary["step_counts"] = {
            "min": 0,
            "max": 0,
            "mean": 0.0,
        }
        summary["max_latent_stage"] = {
            "min": 0,
            "max": 0,
            "mean": 0.0,
        }
        return summary

    summary["step_counts"] = {
        "min": min(step_counts),
        "max": max(step_counts),
        "mean": sum(step_counts) / len(step_counts),
    }
    summary["max_latent_stage"] = {
        "min": min(max_latent_stages),
        "max": max(max_latent_stages),
        "mean": sum(max_latent_stages) / len(max_latent_stages),
    }
    return summary


def _validate_steps(value: Any, path: Path, line_number: int) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + "steps must be an array of strings"
        )
    if not value:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + "steps must be non-empty for Coconut-supervised examples"
        )

    normalized_steps: list[str] = []
    for index, step in enumerate(value):
        normalized_steps.append(
            _require_non_empty_string(
                step,
                f"steps[{index}]",
                path,
                line_number,
            )
        )
    return tuple(normalized_steps)


def _validate_curriculum(
    value: Any,
    steps: Sequence[str],
    path: Path,
    line_number: int,
) -> CurriculumMetadata:
    curriculum = _require_mapping(value, "curriculum", path, line_number)

    max_latent_stage = _require_int(
        curriculum.get("max_latent_stage"),
        "curriculum.max_latent_stage",
        path,
        line_number,
    )
    if max_latent_stage < 0:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + "curriculum.max_latent_stage must be >= 0"
        )

    pad_latent_to_max = _require_bool(
        curriculum.get("pad_latent_to_max"),
        "curriculum.pad_latent_to_max",
        path,
        line_number,
    )
    recommended_c_thought = _require_int(
        curriculum.get("recommended_c_thought"),
        "curriculum.recommended_c_thought",
        path,
        line_number,
    )
    if recommended_c_thought < 1:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + "curriculum.recommended_c_thought must be >= 1"
        )

    if not pad_latent_to_max and max_latent_stage > len(steps):
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + "curriculum.max_latent_stage cannot exceed len(steps) when "
            "curriculum.pad_latent_to_max is false"
        )
    if pad_latent_to_max and max_latent_stage < 1:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + "curriculum.max_latent_stage must be >= 1 when "
            "curriculum.pad_latent_to_max is true"
        )

    stage_hint = _optional_string(
        curriculum.get("stage_hint"),
        "curriculum.stage_hint",
        path,
        line_number,
    )

    return CurriculumMetadata(
        max_latent_stage=max_latent_stage,
        pad_latent_to_max=pad_latent_to_max,
        recommended_c_thought=recommended_c_thought,
        stage_hint=stage_hint,
    )


def _validate_provenance(value: Any, path: Path, line_number: int) -> Provenance:
    provenance = _require_mapping(value, "provenance", path, line_number)
    _require_fields(provenance, REQUIRED_PROVENANCE_FIELDS, path, line_number, "provenance")

    source_type = _require_non_empty_string(
        provenance["source_type"], "provenance.source_type", path, line_number
    )
    source_name = _require_non_empty_string(
        provenance["source_name"], "provenance.source_name", path, line_number
    )
    source_split = _require_non_empty_string(
        provenance["source_split"], "provenance.source_split", path, line_number
    )
    source_record_id = _require_non_empty_string(
        provenance["source_record_id"],
        "provenance.source_record_id",
        path,
        line_number,
    )
    license_name = _require_non_empty_string(
        provenance["license"], "provenance.license", path, line_number
    )
    created_at = _require_non_empty_string(
        provenance["created_at"], "provenance.created_at", path, line_number
    )
    _parse_iso8601_utc(created_at, path, line_number, "provenance.created_at")
    created_by = _require_non_empty_string(
        provenance["created_by"], "provenance.created_by", path, line_number
    )
    annotator = _require_non_empty_string(
        provenance["annotator"], "provenance.annotator", path, line_number
    )
    confidence = _require_float_in_range(
        provenance["confidence"], "provenance.confidence", path, line_number
    )

    session_id = _optional_string(
        provenance.get("session_id"), "provenance.session_id", path, line_number
    )
    message_ids = _optional_string_list(
        provenance.get("message_ids", []), "provenance.message_ids", path, line_number
    )
    topic_id = _optional_string(
        provenance.get("topic_id"), "provenance.topic_id", path, line_number
    )
    well_id = _optional_string(
        provenance.get("well_id"), "provenance.well_id", path, line_number
    )
    retrieval_context_id = _optional_string(
        provenance.get("retrieval_context_id"),
        "provenance.retrieval_context_id",
        path,
        line_number,
    )
    notes = _optional_string(
        provenance.get("notes"), "provenance.notes", path, line_number
    )

    return Provenance(
        source_type=source_type,
        source_name=source_name,
        source_split=source_split,
        source_record_id=source_record_id,
        license=license_name,
        created_at=created_at,
        created_by=created_by,
        annotator=annotator,
        confidence=confidence,
        session_id=session_id,
        message_ids=message_ids,
        topic_id=topic_id,
        well_id=well_id,
        retrieval_context_id=retrieval_context_id,
        notes=notes,
    )


def _optional_json_mapping(
    value: Any,
    field_name: str,
    path: Path,
    line_number: int,
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    mapping = _require_mapping(value, field_name, path, line_number)
    return _freeze_json_mapping(mapping, field_name, path, line_number)


def _freeze_json_mapping(
    mapping: Mapping[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> Mapping[str, Any]:
    frozen: dict[str, Any] = {}
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise DatasetValidationError(
                _error_prefix(path, line_number)
                + f"{field_name} keys must be strings"
            )
        normalized_key = key.strip()
        if not normalized_key:
            raise DatasetValidationError(
                _error_prefix(path, line_number)
                + f"{field_name} keys must be non-empty"
            )
        frozen[normalized_key] = _freeze_json_value(
            item,
            f"{field_name}.{normalized_key}",
            path,
            line_number,
        )
    return MappingProxyType(frozen)


def _freeze_json_value(
    value: Any,
    field_name: str,
    path: Path,
    line_number: int,
) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return _freeze_json_mapping(value, field_name, path, line_number)
    if isinstance(value, list):
        return tuple(
            _freeze_json_value(item, f"{field_name}[{index}]", path, line_number)
            for index, item in enumerate(value)
        )
    raise DatasetValidationError(
        _error_prefix(path, line_number)
        + f"{field_name} must contain only JSON-compatible scalars, arrays, or objects"
    )


def _require_fields(
    record: Mapping[str, Any],
    fields: Sequence[str],
    path: Path,
    line_number: int,
    prefix: str | None = None,
) -> None:
    for field_name in fields:
        if field_name not in record:
            qualified_name = f"{prefix}.{field_name}" if prefix else field_name
            raise DatasetValidationError(
                _error_prefix(path, line_number)
                + f"missing required field {qualified_name!r}"
            )


def _require_mapping(value: Any, field_name: str, path: Path, line_number: int) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be an object"
        )
    return value


def _require_non_empty_string(value: Any, field_name: str, path: Path, line_number: int) -> str:
    if not isinstance(value, str):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be a string"
        )
    normalized = value.strip()
    if not normalized:
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be non-empty"
        )
    return normalized


def _optional_string(value: Any, field_name: str, path: Path, line_number: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be a string or null"
        )
    normalized = value.strip()
    return normalized or None


def _optional_string_list(
    value: Any,
    field_name: str,
    path: Path,
    line_number: int,
) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be an array of strings"
        )
    normalized_values: list[str] = []
    for index, item in enumerate(value):
        normalized_values.append(
            _require_non_empty_string(item, f"{field_name}[{index}]", path, line_number)
        )
    return tuple(normalized_values)


def _require_bool(value: Any, field_name: str, path: Path, line_number: int) -> bool:
    if not isinstance(value, bool):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be a boolean"
        )
    return value


def _require_int(value: Any, field_name: str, path: Path, line_number: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetValidationError(
            _error_prefix(path, line_number) + f"{field_name} must be an integer"
        )
    return value


def _require_float_in_range(value: Any, field_name: str, path: Path, line_number: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + f"{field_name} must be a float in [0.0, 1.0]"
        )
    normalized = float(value)
    if normalized < 0.0 or normalized > 1.0:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + f"{field_name} must be in [0.0, 1.0]"
        )
    return normalized


def _parse_iso8601_utc(value: str, path: Path, line_number: int, field_name: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + f"{field_name} must be parseable ISO 8601 with timezone"
        ) from exc
    if parsed.tzinfo is None:
        raise DatasetValidationError(
            _error_prefix(path, line_number)
            + f"{field_name} must include a timezone designator"
        )
    return parsed


def _normalize_expected_split(expected_split: str | None) -> str | None:
    if expected_split is None:
        return None
    normalized = expected_split.strip()
    if normalized not in ALLOWED_SPLITS:
        raise ValueError(f"expected_split must be one of {sorted(ALLOWED_SPLITS)}")
    return normalized


def _error_prefix(path: Path, line_number: int) -> str:
    return f"{path}:{line_number}: "


__all__ = [
    "ALLOWED_SPLITS",
    "CoconutExample",
    "CurriculumMetadata",
    "DatasetValidationError",
    "LoadedCoconutDataset",
    "Provenance",
    "iter_coconut_jsonl",
    "load_coconut_jsonl",
    "summarize_coconut_dataset",
    "validate_coconut_record",
]
