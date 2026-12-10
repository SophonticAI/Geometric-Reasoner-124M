"""Public CLI for the eval-only Perturbation Paradigm kit."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

from .io import load_pairs, write_pairs
from .negative_control import build_report, write_report
from .records import PairRecord, SCHEMA_VERSION, RecordValidationError
from . import prontoqa, prosqa, ruletaker


def build_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pp-build",
        description="Build PairRecord/v1 artifacts from canonical benchmark sources.",
    )
    subparsers = parser.add_subparsers(dest="surface", required=True)

    prosqa_parser = subparsers.add_parser("prosqa", help="Build canonical ProsQA pairs")
    _add_build_common_args(prosqa_parser)

    prontoqa_parser = subparsers.add_parser("prontoqa", help="Build canonical ProntoQA pairs")
    _add_build_common_args(prontoqa_parser)
    prontoqa_parser.add_argument("--hop-count", type=int, default=None)

    ruletaker_parser = subparsers.add_parser("ruletaker", help="Build RuleTaker pairs")
    _add_build_common_args(ruletaker_parser)
    ruletaker_parser.add_argument("--max-records", type=int, default=None)

    ruletaker_raw_parser = subparsers.add_parser(
        "ruletaker-raw",
        help="Build RuleTaker pairs directly from raw tasksource/ruletaker rows",
    )
    _add_ruletaker_raw_args(ruletaker_raw_parser)

    args = parser.parse_args(argv)
    if args.surface == "prosqa":
        _build_prosqa(args)
    elif args.surface == "prontoqa":
        _build_prontoqa(args)
    elif args.surface == "ruletaker":
        _build_ruletaker(args)
    elif args.surface == "ruletaker-raw":
        _build_ruletaker_raw(args)
    else:  # pragma: no cover - argparse enforces choices
        raise ValueError(f"unknown surface: {args.surface}")


def control_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pp-control",
        description="Run negative controls over a PairRecord/v1 artifact.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        required=True,
        help="One or more PairRecord/v1 JSONL inputs",
    )
    parser.add_argument("--output", required=True, help="Negative-control JSON output")
    parser.add_argument(
        "--backend",
        choices=("random", "mlx-lm-choice"),
        required=True,
        help="Control backend",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random backend seed")
    parser.add_argument("--model", default="gpt2", help="MLX-LM model id")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional smoke subset")
    parser.add_argument(
        "--sample-strategy",
        choices=("prefix", "uniform", "family"),
        default="family",
        help="How --max-pairs chooses the bounded sample",
    )
    parser.add_argument("--sample-seed", type=int, default=0, help="Seed for uniform/family sampling")
    parser.add_argument(
        "--include-predictions",
        action="store_true",
        help="Include per-pair predictions in the JSON report",
    )
    parser.add_argument("--manifest", default=None, help="Manifest to update with this report")
    parser.add_argument(
        "--control-name",
        default=None,
        help="Manifest negative_controls key; defaults from backend/model/seed",
    )
    args = parser.parse_args(argv)

    pairs = _load_pair_paths(args.pairs)
    source_pair_count = len(pairs)
    if args.max_pairs is not None:
        pairs = _sample_pairs(
            pairs,
            max_pairs=args.max_pairs,
            strategy=args.sample_strategy,
            seed=args.sample_seed,
        )
    report = build_report(
        pairs,
        pairs_path=args.pairs[0] if len(args.pairs) == 1 else args.pairs,
        backend=args.backend,
        seed=args.seed,
        model=args.model if args.backend == "mlx-lm-choice" else None,
        include_predictions=args.include_predictions,
        sample_strategy=args.sample_strategy if args.max_pairs is not None else None,
        sample_seed=args.sample_seed if args.max_pairs is not None else None,
        source_pair_count=source_pair_count if args.max_pairs is not None else None,
    )
    write_report(args.output, report)
    if args.manifest:
        _attach_control(
            manifest_path=Path(args.manifest),
            report_path=Path(args.output),
            backend=args.backend,
            model=args.model if args.backend == "mlx-lm-choice" else None,
            seed=args.seed if args.backend == "random" else None,
            max_pairs=args.max_pairs,
            sample_strategy=args.sample_strategy if args.max_pairs is not None else None,
            sample_seed=args.sample_seed if args.max_pairs is not None else None,
            source_pair_count=source_pair_count if args.max_pairs is not None else None,
            control_name=args.control_name or _default_control_name(args),
        )
    print(json.dumps(report.to_dict()["metrics"], indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pp-validate",
        description="Validate PairRecord/v1 JSONL artifacts and report counts.",
    )
    parser.add_argument("paths", nargs="+", help="PairRecord/v1 JSONL artifacts")
    args = parser.parse_args(argv)

    results: dict[str, dict[str, object]] = {}
    for path in args.paths:
        pairs = load_pairs(path)
        results[path] = _summarize_pairs(pairs)
    print(json.dumps(results, indent=2, sort_keys=True))


def _add_build_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Canonical benchmark source JSON")
    parser.add_argument("--split", required=True, help="Split or variant label")
    parser.add_argument("--output", required=True, help="PairRecord/v1 JSONL output")
    parser.add_argument("--manifest", required=True, help="Build manifest JSON output")
    parser.add_argument("--max-per-family", type=int, default=None)
    parser.add_argument(
        "--shard-size",
        type=int,
        default=None,
        help="Write N records per shard instead of a single JSONL artifact",
    )


def _add_ruletaker_raw_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=None, help="Raw tasksource/ruletaker JSON or JSONL")
    parser.add_argument("--hf-dataset", default=None, help="Load raw rows from a Hugging Face dataset id")
    parser.add_argument("--hf-split", default="test", help="Hugging Face split when --hf-dataset is used")
    parser.add_argument("--hf-revision", default=None, help="Optional Hugging Face dataset revision")
    parser.add_argument("--split", required=True, help="Split or variant label")
    parser.add_argument("--output", required=True, help="PairRecord/v1 JSONL output")
    parser.add_argument("--manifest", required=True, help="Build manifest JSON output")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-per-family", type=int, default=None)
    parser.add_argument(
        "--max-holds-per-cell",
        type=int,
        default=None,
        help="Cap fact_hold controls per config x original-answer cell",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(ruletaker.SYMBOLIC_CONFIGS),
        help="RuleTaker configs to include",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=None,
        help="Write N records per shard instead of a single JSONL artifact",
    )


def _build_prosqa(args: argparse.Namespace) -> None:
    source_path = Path(args.input)
    source_hash = prosqa.source_sha256(source_path)
    pairs = prosqa.build_pairs(
        prosqa.load_raw_records(source_path),
        split=args.split,
        source_artifact_sha256=source_hash,
        max_per_family=args.max_per_family,
    )
    _write_build_outputs(
        pairs=pairs,
        output=Path(args.output),
        manifest=Path(args.manifest),
        source=source_path,
        source_hash=source_hash,
        split=args.split,
        builder="perturbation_paradigm.prosqa.build_pairs",
        max_per_family=args.max_per_family,
        shard_size=args.shard_size,
        extra={},
    )


def _build_prontoqa(args: argparse.Namespace) -> None:
    source_path = Path(args.input)
    source_hash = prontoqa.source_sha256(source_path)
    hop_count = args.hop_count if args.hop_count is not None else prontoqa.infer_hop_count(source_path)
    pairs = prontoqa.build_pairs(
        prontoqa.load_raw_records(source_path),
        split=args.split,
        source_artifact_sha256=source_hash,
        hop_count=hop_count,
        max_per_family=args.max_per_family,
    )
    _write_build_outputs(
        pairs=pairs,
        output=Path(args.output),
        manifest=Path(args.manifest),
        source=source_path,
        source_hash=source_hash,
        split=args.split,
        builder="perturbation_paradigm.prontoqa.build_pairs",
        max_per_family=args.max_per_family,
        shard_size=args.shard_size,
        extra={"hop_count": hop_count},
    )


def _build_ruletaker(args: argparse.Namespace) -> None:
    source_path = Path(args.input)
    source_hash = ruletaker.source_sha256(source_path)
    pairs = ruletaker.build_pairs(
        ruletaker.load_pair_rows(source_path, max_records=args.max_records),
        split=args.split,
        source_artifact_sha256=source_hash,
    )
    _write_build_outputs(
        pairs=pairs,
        output=Path(args.output),
        manifest=Path(args.manifest),
        source=source_path,
        source_hash=source_hash,
        split=args.split,
        builder="perturbation_paradigm.ruletaker.build_pairs",
        max_per_family=args.max_per_family,
        shard_size=args.shard_size,
        extra={"max_records": args.max_records},
    )


def _build_ruletaker_raw(args: argparse.Namespace) -> None:
    if bool(args.input) == bool(args.hf_dataset):
        raise RecordValidationError("provide exactly one of --input or --hf-dataset")
    if args.input:
        source = Path(args.input)
        rows = ruletaker.load_raw_rows(source, max_records=args.max_records)
        source_descriptor = str(source)
        source_hash = ruletaker.source_sha256(source)
        source_kind = "json"
    else:
        rows = ruletaker.load_hf_rows(
            dataset=args.hf_dataset,
            split=args.hf_split,
            revision=args.hf_revision,
            max_records=args.max_records,
        )
        source_descriptor = f"hf://{args.hf_dataset}/{args.hf_split}"
        if args.hf_revision:
            source_descriptor = f"{source_descriptor}@{args.hf_revision}"
        source_hash = ruletaker.raw_rows_sha256(rows)
        source_kind = "huggingface"
    pairs = ruletaker.build_pairs_from_raw_rows(
        rows,
        split=args.split,
        source_artifact_sha256=source_hash,
        configs=args.configs,
        max_pairs_per_family=args.max_per_family,
        max_holds_per_cell=args.max_holds_per_cell,
    )
    _write_build_outputs(
        pairs=pairs,
        output=Path(args.output),
        manifest=Path(args.manifest),
        source=source_descriptor,
        source_hash=source_hash,
        split=args.split,
        builder="perturbation_paradigm.ruletaker.build_pairs_from_raw_rows",
        max_per_family=args.max_per_family,
        shard_size=args.shard_size,
        extra={
            "configs": args.configs,
            "max_holds_per_cell": args.max_holds_per_cell,
            "max_records": args.max_records,
            "source_kind": source_kind,
        },
    )


def _write_build_outputs(
    *,
    pairs: list[PairRecord],
    output: Path,
    manifest: Path,
    source: Path | str,
    source_hash: str,
    split: str,
    builder: str,
    max_per_family: int | None,
    shard_size: int | None,
    extra: dict[str, object],
) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "builder": builder,
        "max_per_family": max_per_family,
        "source": str(source),
        "source_artifact_sha256": source_hash,
        "split": split,
        "summary": _summarize_pairs(pairs),
        **extra,
    }
    if shard_size:
        if shard_size <= 0:
            raise ValueError("--shard-size must be positive")
        data["artifacts"] = _write_shards(output, pairs, shard_size)
        data["shard_size"] = shard_size
    else:
        write_pairs(output, pairs)
        data["artifact"] = str(output)
        data["artifact_sha256"] = _sha256_file(output)
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(data["summary"], indent=2, sort_keys=True))


def _write_shards(
    output: Path,
    pairs: list[PairRecord],
    shard_size: int,
) -> list[dict[str, object]]:
    artifacts: list[dict[str, object]] = []
    stem = output.name
    suffix = "".join(output.suffixes) or ".jsonl"
    if stem.endswith(suffix):
        stem = stem[: -len(suffix)]
    for shard_index, start in enumerate(range(0, len(pairs), shard_size)):
        shard_pairs = pairs[start : start + shard_size]
        shard_path = output.with_name(f"{stem}.part-{shard_index:03d}{suffix}")
        write_pairs(shard_path, shard_pairs)
        artifacts.append(
            {
                "path": str(shard_path),
                "sha256": _sha256_file(shard_path),
                "n_pairs": len(shard_pairs),
            }
        )
    return artifacts


def _summarize_pairs(pairs: Iterable[PairRecord]) -> dict[str, object]:
    pair_list = list(pairs)
    by_family = Counter(pair.family for pair in pair_list)
    by_behavior = Counter(pair.expected_behavior for pair in pair_list)
    return {
        "schema_version": SCHEMA_VERSION,
        "n_pairs": len(pair_list),
        "by_family": dict(sorted(by_family.items())),
        "by_expected_behavior": dict(sorted(by_behavior.items())),
    }


def _attach_control(
    *,
    manifest_path: Path,
    report_path: Path,
    backend: str,
    model: str | None,
    seed: int | None,
    max_pairs: int | None,
    sample_strategy: str | None,
    sample_seed: int | None,
    source_pair_count: int | None,
    control_name: str,
) -> None:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RecordValidationError(f"manifest not found: {manifest_path}") from exc
    controls = dict(manifest.get("negative_controls") or {})
    controls[control_name] = {
        "backend": backend,
        "report": str(report_path),
        "report_sha256": _sha256_file(report_path),
    }
    if model is not None:
        controls[control_name]["model"] = model
    if seed is not None:
        controls[control_name]["seed"] = seed
    if max_pairs is not None:
        controls[control_name]["max_pairs"] = max_pairs
    if sample_strategy is not None:
        controls[control_name]["sample_strategy"] = sample_strategy
    if sample_seed is not None:
        controls[control_name]["sample_seed"] = sample_seed
    if source_pair_count is not None:
        controls[control_name]["source_pair_count"] = source_pair_count
    manifest["negative_controls"] = controls
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_pair_paths(paths: list[str]) -> list[PairRecord]:
    pairs: list[PairRecord] = []
    seen: set[str] = set()
    for path in paths:
        for pair in load_pairs(path):
            if pair.pair_id in seen:
                raise RecordValidationError(f"duplicate pair_id across inputs: {pair.pair_id}")
            seen.add(pair.pair_id)
            pairs.append(pair)
    return pairs


def _sample_pairs(
    pairs: list[PairRecord],
    *,
    max_pairs: int,
    strategy: str,
    seed: int,
) -> list[PairRecord]:
    if max_pairs < 0:
        raise RecordValidationError("--max-pairs must be non-negative")
    if len(pairs) <= max_pairs:
        return pairs
    if strategy == "prefix":
        return pairs[:max_pairs]
    rng = random.Random(seed)
    if strategy == "uniform":
        selected = set(rng.sample(range(len(pairs)), max_pairs))
        return [pair for index, pair in enumerate(pairs) if index in selected]
    if strategy != "family":
        raise RecordValidationError(f"unknown sample strategy: {strategy}")

    indexed_groups: dict[str, list[tuple[int, PairRecord]]] = {}
    for index, pair in enumerate(pairs):
        indexed_groups.setdefault(pair.family, []).append((index, pair))
    group_keys = sorted(indexed_groups)
    quota, remainder = divmod(max_pairs, len(group_keys))
    selected_indices: set[int] = set()
    for group_index, key in enumerate(group_keys):
        group = indexed_groups[key]
        target = quota + (1 if group_index < remainder else 0)
        target = min(target, len(group))
        selected_indices.update(index for index, _ in rng.sample(group, target))
    if len(selected_indices) < max_pairs:
        remaining = [
            index for index in range(len(pairs))
            if index not in selected_indices
        ]
        selected_indices.update(rng.sample(remaining, max_pairs - len(selected_indices)))
    return [pair for index, pair in enumerate(pairs) if index in selected_indices]


def _default_control_name(args: argparse.Namespace) -> str:
    if args.backend == "random":
        name = f"random_seed_{args.seed}"
    else:
        name = f"mlx_lm_{args.model.replace('/', '_')}_choice"
    if args.max_pairs is not None:
        name = f"{name}_n{args.max_pairs}"
        if args.sample_strategy != "prefix":
            name = f"{name}_{args.sample_strategy}_seed{args.sample_seed}"
    return name


def _sha256_file(path: Path) -> str:
    return prosqa.source_sha256(path)
