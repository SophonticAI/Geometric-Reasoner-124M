"""RuleTaker adapter for eval-only PairRecord/v1 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .io import write_pairs
from .records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    canonical_json,
    sha256_prefixed_json,
    sha256_prefixed_text,
)
from .prosqa import source_sha256
from .ruletaker_symbolic import (
    collect_entities,
    flip_fact_negation,
    label_premise,
    parse_fact,
    parse_question,
    parse_theory,
    query_label,
    render_premise,
    split_sentences,
)


RULETAKER_CITATION = "clark2020ruletaker"
RULETAKER_LICENSE = "Apache-2.0"
BOOLEAN_CONTRACT = AnswerContract(
    kind="boolean",
    labels=("True", "False"),
    surface_forms={
        "True": ("true", "yes"),
        "False": ("false", "no"),
    },
)
LABEL_MAP = {"entailment": "True", "not entailment": "False"}
SYMBOLIC_CONFIGS = (
    "depth-0",
    "depth-1",
    "depth-2",
    "depth-3",
    "depth-5",
    "depth-3ext",
)


def load_pair_rows(path: str | Path, *, max_records: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_records is not None and len(rows) >= max_records:
                break
    return rows


def load_raw_rows(path: str | Path, *, max_records: int | None = None) -> list[dict[str, Any]]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        loaded = json.loads(text)
        rows = list(loaded if isinstance(loaded, list) else loaded.get("records", []))
        return rows[:max_records] if max_records is not None else rows
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
        if max_records is not None and len(rows) >= max_records:
            break
    return rows


def load_hf_rows(
    *,
    dataset: str = "tasksource/ruletaker",
    split: str = "test",
    revision: str | None = None,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - exercised only without optional dependency
        raise RuntimeError("install the hf extra to load RuleTaker directly from Hugging Face") from exc

    kwargs: dict[str, Any] = {"split": split}
    if revision:
        kwargs["revision"] = revision
    dataset_rows = load_dataset(dataset, **kwargs)
    rows: list[dict[str, Any]] = []
    for row in dataset_rows:
        rows.append(dict(row))
        if max_records is not None and len(rows) >= max_records:
            break
    return rows


def raw_rows_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json(dict(row)).encode("utf-8"))
        digest.update(b"\n")
    return "sha256:" + digest.hexdigest()


def build_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str,
    source_artifact_sha256: str,
) -> list[PairRecord]:
    return [
        pair
        for row in records
        if (pair := _build_pair(row, split=split, source_artifact_sha256=source_artifact_sha256))
        is not None
    ]


def build_pairs_from_raw_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str,
    source_artifact_sha256: str,
    configs: Iterable[str] = SYMBOLIC_CONFIGS,
    max_pairs_per_family: int | None = None,
    max_holds_per_cell: int | None = None,
) -> list[PairRecord]:
    allowed_configs = set(configs)
    pairs: list[PairRecord] = []
    family_counts: Counter[str] = Counter()
    hold_cell_counts: Counter[tuple[str, str]] = Counter()

    for row_index, row in enumerate(records):
        cfg = str(row.get("config") or "")
        if cfg not in allowed_configs:
            continue
        gold = LABEL_MAP.get(str(row.get("label") or ""))
        if gold is None:
            continue
        context = str(row.get("context") or row.get("premise") or "")
        question_text = str(row.get("question") or "")
        facts, rules, unparsed = parse_theory(context)
        question = parse_question(question_text)
        if unparsed > 0 or question is None or not facts:
            continue
        original_answer = query_label(
            facts,
            rules,
            collect_entities(facts),
            question,
            mode="CWA",
            premise_cwa=True,
        )
        if original_answer != gold:
            continue
        sentences = split_sentences(context)
        original_premise = render_premise(sentences)
        for fact_index, fact_text in enumerate(sentences):
            if parse_fact(fact_text) is None:
                continue
            flipped_fact = flip_fact_negation(fact_text)
            if not flipped_fact:
                continue
            modified = list(sentences)
            modified[fact_index] = flipped_fact
            perturbed_premise = render_premise(modified)
            perturbed_answer = label_premise(perturbed_premise, question_text)
            if perturbed_answer not in {"True", "False"}:
                continue
            if perturbed_answer == original_answer:
                family = "fact_hold"
                expected_behavior = "hold"
                hold_cell = (cfg, original_answer)
                if max_holds_per_cell is not None and hold_cell_counts[hold_cell] >= max_holds_per_cell:
                    continue
                hold_cell_counts[hold_cell] += 1
            else:
                family = "fact_flip"
                expected_behavior = "flip"
            if max_pairs_per_family is not None and family_counts[family] >= max_pairs_per_family:
                continue
            family_counts[family] += 1
            pairs.append(
                _build_symbolic_pair(
                    row=row,
                    row_index=row_index,
                    split=split,
                    source_artifact_sha256=source_artifact_sha256,
                    fact_index=fact_index,
                    fact_text=fact_text,
                    flipped_fact=flipped_fact,
                    original_premise=original_premise,
                    perturbed_premise=perturbed_premise,
                    original_answer=original_answer,
                    perturbed_answer=perturbed_answer,
                    family=family,
                    expected_behavior=expected_behavior,
                )
            )
    return pairs


def _build_pair(
    record: Mapping[str, Any],
    *,
    split: str,
    source_artifact_sha256: str,
) -> PairRecord | None:
    original = dict(record.get("original") or {})
    perturbed = dict(record.get("perturbed") or {})
    original_answer = str(original.get("answer") or "")
    perturbed_answer = str(perturbed.get("answer") or "")
    if original_answer not in BOOLEAN_CONTRACT.labels or perturbed_answer not in BOOLEAN_CONTRACT.labels:
        return None
    if original_answer == perturbed_answer:
        return None

    pair_id = str(record.get("pair_id") or "")
    if not pair_id:
        return None

    original_prompt = _prompt(str(original.get("premise") or ""), str(original.get("question") or ""))
    perturbed_prompt = _prompt(str(perturbed.get("premise") or ""), str(perturbed.get("question") or ""))
    source = dict(record.get("source") or {})
    perturbation = dict(record.get("perturbation") or {})
    metadata = dict(record.get("metadata") or {})
    construction_payload = {
        "pair_id": pair_id,
        "perturbation": perturbation,
        "original_answer": original_answer,
        "perturbed_answer": perturbed_answer,
    }
    return PairRecord(
        pair_id=f"ruletaker_{split}_{pair_id}",
        family="fact_flip",
        expected_behavior="flip",
        answer_contract=BOOLEAN_CONTRACT,
        original=PairSide(prompt=original_prompt, answer=original_answer),
        perturbed=PairSide(prompt=perturbed_prompt, answer=perturbed_answer),
        source=SourceRef(
            benchmark="ruletaker",
            source_item_id=str(source.get("row_id") or pair_id),
            license=RULETAKER_LICENSE,
            citation=RULETAKER_CITATION,
            source_artifact_sha256=source_artifact_sha256,
        ),
        validation=ValidationRef(
            original_record_sha256=sha256_prefixed_text(canonical_json(dict(record))),
            perturbed_construction_sha256=sha256_prefixed_json(construction_payload),
        ),
        ext={
            "x-ruletaker-config": str(metadata.get("config") or source.get("config") or ""),
            "x-ruletaker-transition": str(metadata.get("transition") or ""),
            "x-ruletaker-source-dataset": str(source.get("dataset") or ""),
            "x-ruletaker-source-revision": str(source.get("revision") or ""),
            "x-ruletaker-loadbearing-unit": str(perturbation.get("loadbearing_unit") or ""),
        },
    )


def _build_symbolic_pair(
    *,
    row: Mapping[str, Any],
    row_index: int,
    split: str,
    source_artifact_sha256: str,
    fact_index: int,
    fact_text: str,
    flipped_fact: str,
    original_premise: str,
    perturbed_premise: str,
    original_answer: str,
    perturbed_answer: str,
    family: str,
    expected_behavior: str,
) -> PairRecord:
    cfg = str(row.get("config") or "")
    source_row_id = str(row.get("id") or f"tasksource_ruletaker_{split}_{cfg}_{row_index:06d}")
    pair_id = f"ruletaker_{split}_{cfg}_{row_index:06d}_fact{fact_index}_{family}"
    transition = f"{original_answer}->{perturbed_answer}"
    construction_payload = {
        "pair_id": pair_id,
        "fact_index": fact_index,
        "from": fact_text,
        "to": flipped_fact,
        "original_answer": original_answer,
        "perturbed_answer": perturbed_answer,
        "family": family,
        "expected_behavior": expected_behavior,
    }
    return PairRecord(
        pair_id=pair_id,
        family=family,
        expected_behavior=expected_behavior,
        answer_contract=BOOLEAN_CONTRACT,
        original=PairSide(prompt=_prompt(original_premise, str(row.get("question") or "")), answer=original_answer),
        perturbed=PairSide(prompt=_prompt(perturbed_premise, str(row.get("question") or "")), answer=perturbed_answer),
        source=SourceRef(
            benchmark="ruletaker",
            source_item_id=source_row_id,
            license=RULETAKER_LICENSE,
            citation=RULETAKER_CITATION,
            source_artifact_sha256=source_artifact_sha256,
        ),
        validation=ValidationRef(
            original_record_sha256=sha256_prefixed_text(canonical_json(dict(row))),
            perturbed_construction_sha256=sha256_prefixed_json(construction_payload),
        ),
        ext={
            "x-ruletaker-config": cfg,
            "x-ruletaker-transition": transition,
            "x-ruletaker-source-dataset": "tasksource/ruletaker",
            "x-ruletaker-loadbearing-unit": f"facts[{fact_index}]",
            "x-ruletaker-perturbation": "fact_negation_toggle",
        },
    )


def _prompt(premise: str, question: str) -> str:
    premise = premise.strip()
    question = question.strip()
    if question and not question.endswith("."):
        question = f"{question}."
    return f"{premise} True or false: {question}".strip()


def summarize_pairs(pairs: Iterable[PairRecord]) -> dict[str, Any]:
    pair_list = list(pairs)
    return {
        "schema_version": "perturbation-paradigm/PairRecord/v1",
        "n_pairs": len(pair_list),
        "by_family": dict(sorted(Counter(pair.family for pair in pair_list).items())),
        "by_expected_behavior": dict(sorted(Counter(pair.expected_behavior for pair in pair_list).items())),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Canonical RuleTaker pair JSONL")
    parser.add_argument("--split", required=True, help="Split/variant label for source ids")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--output", required=True, help="PairRecord/v1 JSONL output")
    parser.add_argument("--manifest", required=True, help="Build manifest JSON output")
    args = parser.parse_args()

    source_path = Path(args.input)
    source_hash = source_sha256(source_path)
    pairs = build_pairs(
        load_pair_rows(source_path, max_records=args.max_records),
        split=args.split,
        source_artifact_sha256=source_hash,
    )
    write_pairs(args.output, pairs)
    manifest = {
        "artifact": args.output,
        "artifact_sha256": source_sha256(args.output),
        "builder": "perturbation_paradigm.ruletaker.build_pairs",
        "max_records": args.max_records,
        "source": str(source_path),
        "source_artifact_sha256": source_hash,
        "split": args.split,
        "summary": summarize_pairs(pairs),
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
