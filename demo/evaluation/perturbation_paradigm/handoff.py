"""Producer-facing curriculum manifests and per-pair public result rows."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .io import load_pairs
from .records import PairRecord, canonical_json


TEST_CURRICULUM_SCHEMA_VERSION = "perturbation-paradigm/TestCurriculum/v1"
PAIR_RESULT_SCHEMA_VERSION = "perturbation-paradigm/PairResult/v1"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SAMPLE_STRATEGIES = frozenset({"full", "family_balanced", "uniform"})
_DEMO_EXT_FIELDS: Mapping[str, type] = {
    "x-demo-level-id": str,
    "x-demo-level-label": str,
    "x-demo-level-ordinal": int,
    "x-demo-task-type": str,
    "x-demo-hop-count": int,
    "x-demo-distractor-count": int,
    "x-demo-changed-before": str,
    "x-demo-changed-after": str,
    "x-demo-changed-occurrence": int,
}


class HandoffValidationError(ValueError):
    """Raised when producer handoff data can drift from scientific data."""


def validate_demo_pair_metadata(pair: PairRecord) -> None:
    """Validate the presentation projection carried by PairRecord.ext."""

    for key, expected_type in _DEMO_EXT_FIELDS.items():
        if key not in pair.ext:
            raise HandoffValidationError(f"{pair.pair_id}: missing ext.{key}")
        value = pair.ext[key]
        if expected_type is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise HandoffValidationError(f"{pair.pair_id}: ext.{key} must be an integer")
            if value < 0:
                raise HandoffValidationError(f"{pair.pair_id}: ext.{key} must be >= 0")
        elif not isinstance(value, str) or not value.strip():
            raise HandoffValidationError(
                f"{pair.pair_id}: ext.{key} must be a non-empty string"
            )

    _identifier(str(pair.ext["x-demo-level-id"]), f"{pair.pair_id}: level id")
    if int(pair.ext["x-demo-level-ordinal"]) < 1:
        raise HandoffValidationError(
            f"{pair.pair_id}: ext.x-demo-level-ordinal must be >= 1"
        )

    before = str(pair.ext["x-demo-changed-before"])
    after = str(pair.ext["x-demo-changed-after"])
    occurrence = int(pair.ext["x-demo-changed-occurrence"])
    if before == after:
        raise HandoffValidationError(f"{pair.pair_id}: changed premise must differ")
    if pair.original.prompt.count(before) <= occurrence:
        raise HandoffValidationError(
            f"{pair.pair_id}: changed-before occurrence is absent from original.prompt"
        )
    if pair.perturbed.prompt.count(after) <= occurrence:
        raise HandoffValidationError(
            f"{pair.pair_id}: changed-after occurrence is absent from perturbed.prompt"
        )


def build_test_curriculum_manifest(
    pairs: Sequence[PairRecord],
    *,
    pairs_path: str | Path,
    curriculum_id: str,
    title: str,
    frozen_at: str,
    sample_strategy: str,
    sample_seed: int | None,
) -> dict[str, Any]:
    """Build the ordered, hash-bound index Kacper and model runners share."""

    _identifier(curriculum_id, "curriculum_id")
    if not title.strip():
        raise HandoffValidationError("title must be a non-empty string")
    if not frozen_at.strip():
        raise HandoffValidationError("frozen_at must be a non-empty ISO-8601 string")
    try:
        parsed_timestamp = datetime.fromisoformat(frozen_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HandoffValidationError("frozen_at must be ISO-8601") from exc
    if parsed_timestamp.tzinfo is None:
        raise HandoffValidationError("frozen_at must include a timezone")
    if sample_strategy not in _SAMPLE_STRATEGIES:
        raise HandoffValidationError(
            f"sample_strategy must be one of {sorted(_SAMPLE_STRATEGIES)}"
        )
    if sample_strategy != "full" and sample_seed is None:
        raise HandoffValidationError("sample_seed is required for bounded sampling")
    if sample_seed is not None and (
        isinstance(sample_seed, bool) or not isinstance(sample_seed, int) or sample_seed < 0
    ):
        raise HandoffValidationError("sample_seed must be an integer >= 0 or null")
    if not pairs:
        raise HandoffValidationError("test curriculum must contain at least one pair")

    source = Path(pairs_path)
    artifact_pairs = load_pairs(source)
    if [pair.to_dict() for pair in artifact_pairs] != [pair.to_dict() for pair in pairs]:
        raise HandoffValidationError(
            "pairs argument does not exactly match the ordered PairRecord artifact"
        )
    digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    seen_pair_ids: set[str] = set()
    levels: dict[str, dict[str, Any]] = {}
    ordinals: dict[int, str] = {}
    behavior_counts: Counter[str] = Counter()

    for pair in pairs:
        validate_demo_pair_metadata(pair)
        if pair.pair_id in seen_pair_ids:
            raise HandoffValidationError(f"duplicate pair_id: {pair.pair_id}")
        seen_pair_ids.add(pair.pair_id)
        behavior_counts[pair.expected_behavior] += 1

        level_id = str(pair.ext["x-demo-level-id"])
        level_label = str(pair.ext["x-demo-level-label"])
        ordinal = int(pair.ext["x-demo-level-ordinal"])
        if ordinal in ordinals and ordinals[ordinal] != level_id:
            raise HandoffValidationError(
                f"level ordinal {ordinal} is shared by {ordinals[ordinal]!r} and {level_id!r}"
            )
        ordinals[ordinal] = level_id
        level = levels.setdefault(
            level_id,
            {
                "level_id": level_id,
                "display_name": level_label,
                "ordinal": ordinal,
                "pair_ids": [],
                "flip_count": 0,
                "hold_count": 0,
                "hops": [],
                "distractors": [],
            },
        )
        if level["display_name"] != level_label or level["ordinal"] != ordinal:
            raise HandoffValidationError(f"inconsistent metadata for level {level_id!r}")
        level["pair_ids"].append(pair.pair_id)
        level[f"{pair.expected_behavior}_count"] += 1
        level["hops"].append(int(pair.ext["x-demo-hop-count"]))
        level["distractors"].append(int(pair.ext["x-demo-distractor-count"]))

    rendered_levels: list[dict[str, Any]] = []
    for level in sorted(levels.values(), key=lambda item: item["ordinal"]):
        rendered_levels.append(
            {
                "level_id": level["level_id"],
                "display_name": level["display_name"],
                "ordinal": level["ordinal"],
                "difficulty": {
                    "hops_min": min(level["hops"]),
                    "hops_max": max(level["hops"]),
                    "distractors_min": min(level["distractors"]),
                    "distractors_max": max(level["distractors"]),
                },
                "counts": {
                    "total": len(level["pair_ids"]),
                    "flip": level["flip_count"],
                    "hold": level["hold_count"],
                },
                "pair_ids": level["pair_ids"],
            }
        )

    return {
        "schema_version": TEST_CURRICULUM_SCHEMA_VERSION,
        "curriculum_id": curriculum_id,
        "title": title,
        "frozen_at": frozen_at,
        "pair_contract": "perturbation-paradigm/PairRecord/v1",
        "artifact": {
            "file": source.name,
            "sha256": digest,
            "pair_count": len(pairs),
        },
        "selection": {
            "strategy": sample_strategy,
            "seed": sample_seed,
        },
        "counts": {
            "total": len(pairs),
            "flip": behavior_counts["flip"],
            "hold": behavior_counts["hold"],
        },
        "levels": rendered_levels,
        "disclosure": {
            "public_puzzles_only": True,
            "contains_checkpoint_paths": False,
            "contains_model_internals": False,
            "contains_training_recipe": False,
        },
    }


def build_pair_result(
    pair: PairRecord,
    *,
    curriculum_id: str,
    curriculum_sha256: str,
    run_id: str,
    model_id: str,
    original_output: str,
    perturbed_output: str,
) -> dict[str, Any]:
    """Derive one public result row from exact outputs and the canonical pair."""

    for value, context in (
        (curriculum_id, "curriculum_id"),
        (run_id, "run_id"),
        (model_id, "model_id"),
    ):
        _identifier(value, context)
    _sha256(curriculum_sha256, "curriculum_sha256")
    if not isinstance(original_output, str) or not isinstance(perturbed_output, str):
        raise HandoffValidationError("display outputs must be strings")

    original_parsed = pair.answer_contract.parse(original_output)
    perturbed_parsed = pair.answer_contract.parse(perturbed_output)
    original_correct = original_parsed == pair.original.answer
    perturbed_correct = perturbed_parsed == pair.perturbed.answer
    prediction_changed = (
        None
        if original_parsed is None or perturbed_parsed is None
        else original_parsed != perturbed_parsed
    )

    return {
        "schema_version": PAIR_RESULT_SCHEMA_VERSION,
        "curriculum_id": curriculum_id,
        "curriculum_sha256": curriculum_sha256,
        "run_id": run_id,
        "model_id": model_id,
        "pair_id": pair.pair_id,
        "expected_behavior": pair.expected_behavior,
        "original": _result_side(original_output, original_parsed, original_correct),
        "perturbed": _result_side(perturbed_output, perturbed_parsed, perturbed_correct),
        "prediction_changed": prediction_changed,
        "strict_flip_success": (
            original_correct and perturbed_correct
            if pair.expected_behavior == "flip"
            else None
        ),
        "hold_success": (
            original_correct and perturbed_correct
            if pair.expected_behavior == "hold"
            else None
        ),
    }


def validate_pair_result(data: Mapping[str, Any], pair: PairRecord) -> None:
    """Reject stale, hand-edited, or semantically inconsistent result rows."""

    required = {
        "schema_version",
        "curriculum_id",
        "curriculum_sha256",
        "run_id",
        "model_id",
        "pair_id",
        "expected_behavior",
        "original",
        "perturbed",
        "prediction_changed",
        "strict_flip_success",
        "hold_success",
    }
    if set(data) != required:
        raise HandoffValidationError(
            f"PairResult keys must be exactly {sorted(required)}"
        )
    if data["schema_version"] != PAIR_RESULT_SCHEMA_VERSION:
        raise HandoffValidationError("unsupported PairResult schema_version")
    if data["pair_id"] != pair.pair_id:
        raise HandoffValidationError("PairResult pair_id does not match PairRecord")
    if data["expected_behavior"] != pair.expected_behavior:
        raise HandoffValidationError("PairResult expected_behavior does not match PairRecord")
    for key in ("original", "perturbed"):
        side = data[key]
        if not isinstance(side, Mapping) or set(side) != {
            "display_output",
            "parse_status",
            "parsed_answer",
            "correct",
        }:
            raise HandoffValidationError(f"PairResult.{key} has invalid fields")
        if not isinstance(side["display_output"], str):
            raise HandoffValidationError(f"PairResult.{key}.display_output must be a string")

    expected = build_pair_result(
        pair,
        curriculum_id=str(data["curriculum_id"]),
        curriculum_sha256=str(data["curriculum_sha256"]),
        run_id=str(data["run_id"]),
        model_id=str(data["model_id"]),
        original_output=str(data["original"]["display_output"]),
        perturbed_output=str(data["perturbed"]["display_output"]),
    )
    if dict(data) != expected:
        mismatches = sorted(key for key in required if data[key] != expected[key])
        raise HandoffValidationError(
            f"PairResult derived fields do not match PairRecord and outputs: {mismatches}"
        )


def write_pair_results(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write canonical JSONL and return its SHA256 fingerprint."""

    if not rows:
        raise HandoffValidationError("result set must contain at least one row")
    rendered = "".join(canonical_json(row) + "\n" for row in rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _result_side(output: str, parsed: str | None, correct: bool) -> dict[str, Any]:
    return {
        "display_output": output,
        "parse_status": "parsed" if parsed is not None else "abstained",
        "parsed_answer": parsed,
        "correct": correct,
    }


def _identifier(value: str, context: str) -> None:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise HandoffValidationError(f"{context} is not a stable identifier")


def _sha256(value: str, context: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise HandoffValidationError(f"{context} must be sha256:<64 lowercase hex>")


def load_pair_results(path: str | Path) -> list[Mapping[str, Any]]:
    """Load result JSONL without weakening validation to permissive coercion."""

    rows: list[Mapping[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HandoffValidationError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(row, Mapping):
                raise HandoffValidationError(f"{path}:{line_number}: row must be an object")
            rows.append(row)
    return rows
