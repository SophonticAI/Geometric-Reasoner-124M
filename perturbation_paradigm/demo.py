"""Closed public-output contract for presentation and UI demo bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


DEMO_SCHEMA_VERSION = "perturbation-paradigm/DemoBundle/v1"
DEMO_MANIFEST_SCHEMA_VERSION = "perturbation-paradigm/DemoBundleManifest/v1"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_TRAINING_PARADIGMS = frozenset(
    {
        "vanilla",
        "chain_of_thought",
        "coconut_expanded_curriculum",
        "geometric_reasoning",
        "scale_comparison",
    }
)
_CUSTODY_STATUSES = frozenset({"verified", "unverified", "not_applicable"})
_EVIDENCE_STATUSES = frozenset(
    {"historical_record", "current_reproduction", "live_run"}
)
_METRICS = frozenset(
    {
        "original_accuracy",
        "perturbed_accuracy",
        "strict_flip_rate",
        "hold_success_rate",
        "spurious_change_rate",
    }
)
_SCOPES = frozenset({"public", "internal"})
_PREDICTION_MODES = frozenset(
    {"closed_choice_log_probability", "greedy_generation"}
)
_SAMPLE_STRATEGIES = frozenset({"full", "family_balanced", "uniform"})


class DemoValidationError(ValueError):
    """Raised when a public demo bundle violates DemoBundle/v1."""


def validate_demo_bundle(data: Mapping[str, Any]) -> dict[str, int | str]:
    """Validate a bundle and return a compact UI-facing summary."""

    _expect_keys(
        data,
        required={
            "schema_version",
            "bundle_id",
            "title",
            "generated_at",
            "benchmark",
            "protocol",
            "models",
            "series",
            "disclosure",
        },
        optional={"exemplars"},
        context="bundle",
    )
    if data["schema_version"] != DEMO_SCHEMA_VERSION:
        raise DemoValidationError(
            f"unsupported schema_version: {data['schema_version']!r}"
        )
    _identifier(data, "bundle_id", "bundle")
    _string(data, "title", "bundle")
    _timestamp(data, "generated_at", "bundle")
    _validate_benchmark(_mapping(data, "benchmark", "bundle"))
    _validate_protocol(_mapping(data, "protocol", "bundle"))

    models = _sequence(data, "models", "bundle")
    if not models:
        raise DemoValidationError("bundle.models must not be empty")
    model_ids: set[str] = set()
    for index, raw_model in enumerate(models):
        model = _as_mapping(raw_model, f"bundle.models[{index}]")
        model_id = _validate_model(model, index)
        if model_id in model_ids:
            raise DemoValidationError(f"duplicate model_id: {model_id!r}")
        model_ids.add(model_id)

    series = _sequence(data, "series", "bundle")
    if not series:
        raise DemoValidationError("bundle.series must not be empty")
    series_keys: set[tuple[str, str, str | None]] = set()
    point_count = 0
    evidence_counts: Counter[str] = Counter()
    for index, raw_series in enumerate(series):
        item = _as_mapping(raw_series, f"bundle.series[{index}]")
        model_id, metric, task_family, points = _validate_series(
            item, index, model_ids
        )
        key = (model_id, metric, task_family)
        if key in series_keys:
            raise DemoValidationError(
                f"duplicate series for model_id={model_id!r}, metric={metric!r}, task_family={task_family!r}"
            )
        series_keys.add(key)
        point_count += len(points)
        for point in points:
            evidence_counts[str(point["evidence"]["status"])] += 1

    exemplars = data.get("exemplars", [])
    if not isinstance(exemplars, list):
        raise DemoValidationError("bundle.exemplars must be an array")
    exemplar_ids: set[str] = set()
    for index, raw_exemplar in enumerate(exemplars):
        exemplar = _as_mapping(raw_exemplar, f"bundle.exemplars[{index}]")
        pair_id, status = _validate_exemplar(exemplar, index, model_ids)
        if pair_id in exemplar_ids:
            raise DemoValidationError(f"duplicate exemplar pair_id: {pair_id!r}")
        exemplar_ids.add(pair_id)
        evidence_counts[status] += 1

    _validate_disclosure(_mapping(data, "disclosure", "bundle"))
    return {
        "bundle_id": str(data["bundle_id"]),
        "model_count": len(models),
        "series_count": len(series),
        "point_count": point_count,
        "exemplar_count": len(exemplars),
        **{
            f"evidence_{status}": evidence_counts.get(status, 0)
            for status in sorted(_EVIDENCE_STATUSES)
        },
    }


def write_demo_bundle(
    bundle_path: str | Path,
    manifest_path: str | Path,
    data: Mapping[str, Any],
) -> dict[str, Any]:
    """Write canonical JSON plus a hash-bound manifest after validation."""

    summary = validate_demo_bundle(data)
    rendered = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    digest = "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    target = Path(bundle_path)
    manifest_target = Path(manifest_path)
    if target.resolve() == manifest_target.resolve():
        raise DemoValidationError("bundle and manifest paths must be different")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered)

    manifest: dict[str, Any] = {
        "schema_version": DEMO_MANIFEST_SCHEMA_VERSION,
        "bundle_file": target.name,
        "bundle_schema_version": DEMO_SCHEMA_VERSION,
        "bundle_sha256": digest,
        **summary,
    }
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def demo_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pp-demo",
        description="Build or validate public-output-only DemoBundle/v1 artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Validate and canonicalize a bundle")
    build_parser.add_argument("--input", required=True, help="DemoBundle/v1 JSON input")
    build_parser.add_argument("--output", required=True, help="Canonical bundle JSON output")
    build_parser.add_argument("--manifest", required=True, help="Hash-bound manifest output")

    validate_parser = subparsers.add_parser("validate", help="Validate one or more bundles")
    validate_parser.add_argument("paths", nargs="+", help="DemoBundle/v1 JSON artifacts")

    args = parser.parse_args(argv)
    if args.command == "build":
        data = _load_json(args.input)
        manifest = write_demo_bundle(args.output, args.manifest, data)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return

    results: dict[str, dict[str, int | str]] = {}
    for path in args.paths:
        results[path] = validate_demo_bundle(_load_json(path))
    print(json.dumps(results, indent=2, sort_keys=True))


def _validate_benchmark(data: Mapping[str, Any]) -> None:
    _expect_keys(
        data,
        required={"benchmark_id", "display_name", "scope", "license", "citation"},
        optional={"artifact_sha256"},
        context="bundle.benchmark",
    )
    _identifier(data, "benchmark_id", "bundle.benchmark")
    _string(data, "display_name", "bundle.benchmark")
    _choice(data, "scope", _SCOPES, "bundle.benchmark")
    _string(data, "license", "bundle.benchmark")
    _string(data, "citation", "bundle.benchmark")
    if "artifact_sha256" in data:
        _sha256(data, "artifact_sha256", "bundle.benchmark")


def _validate_protocol(data: Mapping[str, Any]) -> None:
    _expect_keys(
        data,
        required={
            "protocol_id",
            "pair_contract",
            "metric_contract",
            "prediction_mode",
            "sample_strategy",
        },
        optional={"max_pairs_per_level", "sample_seed", "temperature"},
        context="bundle.protocol",
    )
    _identifier(data, "protocol_id", "bundle.protocol")
    _string(data, "pair_contract", "bundle.protocol")
    _string(data, "metric_contract", "bundle.protocol")
    _choice(data, "prediction_mode", _PREDICTION_MODES, "bundle.protocol")
    strategy = _choice(data, "sample_strategy", _SAMPLE_STRATEGIES, "bundle.protocol")
    if strategy != "full" and "sample_seed" not in data:
        raise DemoValidationError(
            "bundle.protocol.sample_seed is required for bounded sampling"
        )
    for key in ("max_pairs_per_level", "sample_seed"):
        if key in data:
            _integer(data, key, "bundle.protocol", minimum=0)
    if "temperature" in data:
        value = _number(data, "temperature", "bundle.protocol")
        if not 0 <= value <= 2:
            raise DemoValidationError("bundle.protocol.temperature must be in [0, 2]")


def _validate_model(data: Mapping[str, Any], index: int) -> str:
    context = f"bundle.models[{index}]"
    _expect_keys(
        data,
        required={
            "model_id",
            "display_name",
            "parameter_count",
            "training_paradigm",
            "custody_status",
        },
        optional={"artifact_sha256", "model_version"},
        context=context,
    )
    model_id = _identifier(data, "model_id", context)
    _string(data, "display_name", context)
    parameter_count = data["parameter_count"]
    if parameter_count is not None:
        _integer(data, "parameter_count", context, minimum=1)
    _choice(data, "training_paradigm", _TRAINING_PARADIGMS, context)
    custody = _choice(data, "custody_status", _CUSTODY_STATUSES, context)
    if "model_version" in data:
        _string(data, "model_version", context)
    if "artifact_sha256" in data:
        _sha256(data, "artifact_sha256", context)
    if custody == "verified" and "artifact_sha256" not in data:
        raise DemoValidationError(
            f"{context}.artifact_sha256 is required when custody_status is verified"
        )
    return model_id


def _validate_series(
    data: Mapping[str, Any],
    index: int,
    model_ids: set[str],
) -> tuple[str, str, str | None, Sequence[Mapping[str, Any]]]:
    context = f"bundle.series[{index}]"
    _expect_keys(
        data,
        required={"model_id", "metric", "points"},
        optional={"task_family"},
        context=context,
    )
    model_id = _identifier(data, "model_id", context)
    if model_id not in model_ids:
        raise DemoValidationError(f"{context}.model_id references an unknown model")
    metric = _choice(data, "metric", _METRICS, context)
    task_family = _string(data, "task_family", context) if "task_family" in data else None
    raw_points = _sequence(data, "points", context)
    if not raw_points:
        raise DemoValidationError(f"{context}.points must not be empty")
    points: list[Mapping[str, Any]] = []
    ordinals: set[int] = set()
    levels: set[str] = set()
    for point_index, raw_point in enumerate(raw_points):
        point = _as_mapping(raw_point, f"{context}.points[{point_index}]")
        _validate_point(point, point_index, context)
        ordinal = int(point["ordinal"])
        level = str(point["level"])
        if ordinal in ordinals:
            raise DemoValidationError(f"{context} has duplicate ordinal {ordinal}")
        if level in levels:
            raise DemoValidationError(f"{context} has duplicate level {level!r}")
        ordinals.add(ordinal)
        levels.add(level)
        points.append(point)
    return model_id, metric, task_family, points


def _validate_point(data: Mapping[str, Any], index: int, parent: str) -> None:
    context = f"{parent}.points[{index}]"
    _expect_keys(
        data,
        required={"level", "ordinal", "n", "value", "evidence"},
        optional={"ci95", "difficulty"},
        context=context,
    )
    _string(data, "level", context)
    _integer(data, "ordinal", context, minimum=0)
    _integer(data, "n", context, minimum=1)
    value = _probability(data, "value", context)
    if "ci95" in data:
        interval = data["ci95"]
        if not isinstance(interval, list) or len(interval) != 2:
            raise DemoValidationError(f"{context}.ci95 must be [low, high]")
        low = _probability_value(interval[0], f"{context}.ci95[0]")
        high = _probability_value(interval[1], f"{context}.ci95[1]")
        if low > value or value > high:
            raise DemoValidationError(f"{context}.ci95 must enclose value")
    if "difficulty" in data:
        _validate_difficulty(_mapping(data, "difficulty", context), f"{context}.difficulty")
    _validate_evidence(_mapping(data, "evidence", context), f"{context}.evidence")


def _validate_difficulty(data: Mapping[str, Any], context: str) -> None:
    allowed = {"hops_min", "hops_max", "distractors_min", "distractors_max"}
    _expect_keys(data, required=set(), optional=allowed, context=context)
    if not data:
        raise DemoValidationError(f"{context} must not be empty")
    for key in allowed:
        if key in data:
            _integer(data, key, context, minimum=0)
    for low_key, high_key in (
        ("hops_min", "hops_max"),
        ("distractors_min", "distractors_max"),
    ):
        if low_key in data and high_key in data and data[low_key] > data[high_key]:
            raise DemoValidationError(f"{context}.{low_key} must be <= {high_key}")


def _validate_evidence(data: Mapping[str, Any], context: str) -> str:
    _expect_keys(
        data,
        required={"status", "report_sha256", "report_schema"},
        optional={"run_id"},
        context=context,
    )
    status = _choice(data, "status", _EVIDENCE_STATUSES, context)
    _sha256(data, "report_sha256", context)
    _string(data, "report_schema", context)
    if "run_id" in data:
        _identifier(data, "run_id", context)
    return status


def _validate_exemplar(
    data: Mapping[str, Any],
    index: int,
    model_ids: set[str],
) -> tuple[str, str]:
    context = f"bundle.exemplars[{index}]"
    _expect_keys(
        data,
        required={
            "pair_id",
            "family",
            "difficulty_label",
            "changed_premise",
            "original",
            "perturbed",
            "predictions",
            "evidence",
        },
        optional=set(),
        context=context,
    )
    pair_id = _identifier(data, "pair_id", context)
    _string(data, "family", context)
    _string(data, "difficulty_label", context)
    for key in ("changed_premise", "original", "perturbed"):
        item = _mapping(data, key, context)
        required = {"before", "after"} if key == "changed_premise" else {"prompt", "gold_answer"}
        _expect_keys(item, required=required, optional=set(), context=f"{context}.{key}")
        for field in required:
            _string(item, field, f"{context}.{key}")
    predictions = _sequence(data, "predictions", context)
    if not predictions:
        raise DemoValidationError(f"{context}.predictions must not be empty")
    prediction_models: set[str] = set()
    for prediction_index, raw_prediction in enumerate(predictions):
        prediction = _as_mapping(
            raw_prediction, f"{context}.predictions[{prediction_index}]"
        )
        prediction_context = f"{context}.predictions[{prediction_index}]"
        _expect_keys(
            prediction,
            required={"model_id", "original", "perturbed"},
            optional=set(),
            context=prediction_context,
        )
        model_id = _identifier(prediction, "model_id", prediction_context)
        if model_id not in model_ids:
            raise DemoValidationError(
                f"{prediction_context}.model_id references an unknown model"
            )
        if model_id in prediction_models:
            raise DemoValidationError(
                f"{context} has duplicate prediction for model_id={model_id!r}"
            )
        prediction_models.add(model_id)
        _string(prediction, "original", prediction_context)
        _string(prediction, "perturbed", prediction_context)
    status = _validate_evidence(
        _mapping(data, "evidence", context), f"{context}.evidence"
    )
    return pair_id, status


def _validate_disclosure(data: Mapping[str, Any]) -> None:
    context = "bundle.disclosure"
    required = {
        "public_output_only",
        "contains_checkpoint_paths",
        "contains_model_internals",
        "contains_training_recipe",
    }
    _expect_keys(data, required=required, optional=set(), context=context)
    expected = {
        "public_output_only": True,
        "contains_checkpoint_paths": False,
        "contains_model_internals": False,
        "contains_training_recipe": False,
    }
    for key, value in expected.items():
        if data[key] is not value:
            raise DemoValidationError(f"{context}.{key} must be {value}")


def _load_json(path: str | Path) -> Mapping[str, Any]:
    data = json.loads(Path(path).read_text())
    return _as_mapping(data, str(path))


def _expect_keys(
    data: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    keys = set(data)
    missing = sorted(required - keys)
    unknown = sorted(keys - required - optional)
    if missing:
        raise DemoValidationError(f"{context} missing required keys: {missing}")
    if unknown:
        raise DemoValidationError(f"{context} has unknown keys: {unknown}")


def _as_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DemoValidationError(f"{context} must be an object")
    return value


def _mapping(data: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    return _as_mapping(data[key], f"{context}.{key}")


def _sequence(data: Mapping[str, Any], key: str, context: str) -> list[Any]:
    value = data[key]
    if not isinstance(value, list):
        raise DemoValidationError(f"{context}.{key} must be an array")
    return value


def _string(data: Mapping[str, Any], key: str, context: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise DemoValidationError(f"{context}.{key} must be a non-empty string")
    return value


def _identifier(data: Mapping[str, Any], key: str, context: str) -> str:
    value = _string(data, key, context)
    if not _ID_RE.fullmatch(value):
        raise DemoValidationError(f"{context}.{key} is not a stable identifier")
    return value


def _sha256(data: Mapping[str, Any], key: str, context: str) -> str:
    value = _string(data, key, context)
    if not _SHA256_RE.fullmatch(value):
        raise DemoValidationError(f"{context}.{key} must be sha256:<64 lowercase hex>")
    return value


def _choice(
    data: Mapping[str, Any], key: str, allowed: frozenset[str], context: str
) -> str:
    value = _string(data, key, context)
    if value not in allowed:
        raise DemoValidationError(
            f"{context}.{key} must be one of {sorted(allowed)}"
        )
    return value


def _integer(
    data: Mapping[str, Any], key: str, context: str, *, minimum: int
) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DemoValidationError(
            f"{context}.{key} must be an integer >= {minimum}"
        )
    return value


def _number(data: Mapping[str, Any], key: str, context: str) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoValidationError(f"{context}.{key} must be numeric")
    return float(value)


def _probability(data: Mapping[str, Any], key: str, context: str) -> float:
    return _probability_value(data[key], f"{context}.{key}")


def _probability_value(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoValidationError(f"{context} must be numeric")
    number = float(value)
    if not 0 <= number <= 1:
        raise DemoValidationError(f"{context} must be in [0, 1]")
    return number


def _timestamp(data: Mapping[str, Any], key: str, context: str) -> str:
    value = _string(data, key, context)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DemoValidationError(f"{context}.{key} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise DemoValidationError(f"{context}.{key} must include a timezone")
    return value


if __name__ == "__main__":
    demo_main()
