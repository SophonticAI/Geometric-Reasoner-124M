"""ProntoQA adapter for the eval-only Perturbation Paradigm engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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


PRONTOQA_CITATION = "saparov-he-2023-prontoqa"
PRONTOQA_LICENSE = "Apache-2.0"
BOOLEAN_CONTRACT = AnswerContract(
    kind="boolean",
    labels=("True", "False"),
    surface_forms={
        "True": ("true", "yes"),
        "False": ("false", "no"),
    },
)


def load_raw_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"ProntoQA raw source must be a JSON object: {path}")

    records: list[dict[str, Any]] = []
    for source_key, item in data.items():
        test_example = dict(item["test_example"])
        test_example["source_key"] = str(source_key)
        records.append(test_example)
    return records


def build_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str,
    source_artifact_sha256: str,
    hop_count: int | None = None,
    max_per_family: int | None = None,
) -> list[PairRecord]:
    """Build terminal-proof flips and distractor controls from canonical ProntoQA."""

    families = ("F1", "C1a")
    remaining = {family: max_per_family for family in families}
    pairs: list[PairRecord] = []

    for row_index, record in enumerate(records):
        for family in families:
            if remaining[family] == 0:
                continue
            pair = _build_pair_for_family(
                record=record,
                split=split,
                row_index=row_index,
                family=family,
                source_artifact_sha256=source_artifact_sha256,
                hop_count=hop_count,
            )
            if pair is None:
                continue
            pairs.append(pair)
            if remaining[family] is not None:
                remaining[family] -= 1
        if all(value == 0 for value in remaining.values()):
            break

    return pairs


def source_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _build_pair_for_family(
    *,
    record: Mapping[str, Any],
    split: str,
    row_index: int,
    family: str,
    source_artifact_sha256: str,
    hop_count: int | None,
) -> PairRecord | None:
    question = str(record["question"]).strip()
    query = str(record["query"]).strip()
    chain = [str(step).strip() for step in record["chain_of_thought"]]
    answer = str(record["answer"])
    if answer not in BOOLEAN_CONTRACT.labels or len(chain) < 3:
        return None

    if family == "F1":
        old_sentence = chain[-2]
        new_sentence = _flip_property_sentence(old_sentence)
        expected_behavior = "flip"
        perturbed_answer = _opposite(answer)
    elif family == "C1a":
        old_sentence, new_sentence = _distractor_property_edit(question, chain, query)
        expected_behavior = "hold"
        perturbed_answer = answer
    else:
        raise ValueError(f"unknown ProntoQA family: {family}")
    if not old_sentence or not new_sentence:
        return None

    perturbed_question = _replace_sentence(question, old_sentence, new_sentence)
    if perturbed_question is None:
        return None

    source_key = str(record.get("source_key") or f"row_{row_index:06d}")
    source_item_id = f"prontoqa_{split}_{source_key}"
    original_prompt = _prompt(question, query)
    perturbed_prompt = _prompt(perturbed_question, query)
    construction_payload = {
        "family": family,
        "old_sentence": old_sentence,
        "new_sentence": new_sentence,
        "expected_behavior": expected_behavior,
    }
    row_payload = dict(record)
    pair_id = f"{source_item_id}_{family.lower()}_{sha256_prefixed_json(construction_payload)[7:15]}"
    return PairRecord(
        pair_id=pair_id,
        family=_family_name(family),
        expected_behavior=expected_behavior,
        answer_contract=BOOLEAN_CONTRACT,
        original=PairSide(prompt=original_prompt, answer=answer),
        perturbed=PairSide(prompt=perturbed_prompt, answer=perturbed_answer),
        source=SourceRef(
            benchmark="prontoqa",
            source_item_id=source_item_id,
            license=PRONTOQA_LICENSE,
            citation=PRONTOQA_CITATION,
            source_artifact_sha256=source_artifact_sha256,
        ),
        validation=ValidationRef(
            original_record_sha256=sha256_prefixed_text(canonical_json(row_payload)),
            perturbed_construction_sha256=sha256_prefixed_json(construction_payload),
        ),
        ext={
            "x-prontoqa-family": family,
            "x-prontoqa-hop-count": hop_count,
            "x-prontoqa-source-key": source_key,
            "x-prontoqa-edited-premise": old_sentence,
        },
    )


def _family_name(family: str) -> str:
    return {
        "F1": "terminal_property_flip",
        "C1a": "distractor_property_control",
    }[family]


def _prompt(question: str, query: str) -> str:
    return f"{question.strip()} {query.strip()}".strip()


def _opposite(answer: str) -> str:
    return {"True": "False", "False": "True"}[answer]


def _replace_sentence(question: str, old_sentence: str, new_sentence: str) -> str | None:
    old = old_sentence.strip()
    if old not in question:
        return None
    return question.replace(old, new_sentence.strip(), 1)


def _sentences(question: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=\.)\s+", question.strip()) if part.strip()]


def _distractor_property_edit(
    question: str,
    chain: list[str],
    query: str,
) -> tuple[str | None, str | None]:
    proof_sentences = set(chain[:-1])
    query_entity, query_predicate = _query_parts(query)
    for sentence in _sentences(question):
        if sentence in proof_sentences:
            continue
        if query_entity and sentence.startswith(f"{query_entity} is "):
            continue
        predicate = _property_predicate(sentence)
        if not predicate or predicate == query_predicate:
            continue
        flipped = _flip_property_sentence(sentence)
        if flipped:
            return sentence, flipped
    return None, None


def _query_parts(query: str) -> tuple[str | None, str | None]:
    match = re.search(r"True or false:\s+(?P<entity>\w+) is (?P<neg>not )?(?P<predicate>\w+)\.", query)
    if not match:
        return None, None
    return match.group("entity"), match.group("predicate")


def _property_predicate(sentence: str) -> str | None:
    match = re.match(r"^(?:Every|Each) \w+ is (?P<tail>.+)\.$", sentence)
    if not match:
        match = re.match(r"^\w+uses are (?P<tail>.+)\.$", sentence)
    if not match:
        return None
    tail = match.group("tail")
    if tail.startswith(("a ", "an ")):
        return None
    predicate = tail[4:] if tail.startswith("not ") else tail
    if _looks_like_type(predicate):
        return None
    return predicate


def _flip_property_sentence(sentence: str) -> str | None:
    stripped = sentence.strip()
    predicate = _property_predicate(stripped)
    if not predicate:
        return None

    prefix, tail = stripped.rsplit(" is ", 1) if " is " in stripped else stripped.rsplit(" are ", 1)
    verb = " is " if " is " in stripped else " are "
    tail = tail[:-1]
    if tail.startswith("not "):
        new_tail = tail[4:]
    else:
        new_tail = f"not {tail}"
    return f"{prefix}{verb}{new_tail}."


def _looks_like_type(value: str) -> bool:
    return value.endswith(("pus", "puses"))


def infer_hop_count(path: Path) -> int | None:
    match = re.search(r"(\d+)hop", path.name)
    return int(match.group(1)) if match else None


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Canonical ProntoQA JSON file")
    parser.add_argument("--split", required=True, help="Split/variant label for source ids")
    parser.add_argument("--max-per-family", type=int, default=None)
    parser.add_argument("--hop-count", type=int, default=None)
    parser.add_argument("--output", required=True, help="PairRecord/v1 JSONL output")
    parser.add_argument("--manifest", required=True, help="Build manifest JSON output")
    args = parser.parse_args()

    source_path = Path(args.input)
    source_hash = source_sha256(source_path)
    hop_count = args.hop_count if args.hop_count is not None else infer_hop_count(source_path)
    pairs = build_pairs(
        load_raw_records(source_path),
        split=args.split,
        source_artifact_sha256=source_hash,
        hop_count=hop_count,
        max_per_family=args.max_per_family,
    )
    write_pairs(args.output, pairs)
    artifact_hash = source_sha256(args.output)
    summary = {
        "schema_version": "perturbation-paradigm/PairRecord/v1",
        "n_pairs": len(pairs),
        "by_family": dict(Counter(pair.family for pair in pairs)),
        "by_expected_behavior": dict(Counter(pair.expected_behavior for pair in pairs)),
    }
    manifest = {
        "artifact": args.output,
        "artifact_sha256": artifact_hash,
        "builder": "perturbation_paradigm.prontoqa.build_pairs",
        "hop_count": hop_count,
        "max_per_family": args.max_per_family,
        "source": str(source_path),
        "source_artifact_sha256": source_hash,
        "split": args.split,
        "summary": summary,
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
