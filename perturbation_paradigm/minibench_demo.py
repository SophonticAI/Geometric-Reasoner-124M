"""Build the balanced MiniBench L1-L10 public demonstration curriculum.

This module is an evaluation adapter.  It consumes the established MiniBench
generator and symbolic verifier; it does not contain or invoke model internals.
The perturbations reproduce the F1 (load-bearing flip) and C1 (irrelevant
distractor control) constructions from MiniBench experiment 005 while keeping
the final artifact in the repository's closed PairRecord contract.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .handoff import build_test_curriculum_manifest
from .records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    canonical_json,
    sha256_prefixed_json,
)


JsonDict = dict[str, Any]

TASKS = ("C1", "C2", "C4", "D1", "D2", "D3")
LEVEL_SURFACES: Mapping[str, Mapping[str, str]] = {
    "L1": {"entity_mode": "single", "premise_order": "chain_first"},
    "L2": {"entity_mode": "single", "premise_order": "shuffled"},
    "L3": {"entity_mode": "dual", "premise_order": "shuffled"},
    "L4": {"entity_mode": "dual", "premise_order": "shuffled"},
    "L5": {"entity_mode": "dual", "premise_order": "chain_last"},
    "L6": {"entity_mode": "dual", "premise_order": "chain_last"},
    "L7": {"entity_mode": "dual", "premise_order": "chain_last"},
    "L8": {"entity_mode": "dual", "premise_order": "chain_last"},
    "L9": {"entity_mode": "dual", "premise_order": "chain_last"},
    "L10": {"entity_mode": "dual", "premise_order": "chain_last"},
}


class MiniBenchDemoError(ValueError):
    """Raised when the established MiniBench path cannot produce the frozen set."""


@dataclass(frozen=True)
class PerturbationCandidate:
    record: Mapping[str, Any]
    expected_behavior: str
    perturbed_prompt: str
    perturbed_expected: str
    modification: Mapping[str, Any]
    consumed_source_ids: frozenset[str]


@dataclass(frozen=True)
class MiniBenchRuntime:
    generate_dataset: Callable[..., Sequence[Any]]
    difficulty_presets: dict[str, dict[str, Any]]
    verify_problem: Callable[[str, str], bool]
    parse_premises: Callable[..., tuple[Any, ...]]
    singularize: Callable[[str], str]
    property_set: frozenset[str]
    generator_source: Path
    verifier_source: Path


def load_minibench_runtime(mini_bench_path: str | Path | None = None) -> MiniBenchRuntime:
    """Load the bundled `qsd_generators.minibench` runtime or a concrete MiniBench path."""

    if mini_bench_path is None:
        from qsd_generators.minibench import generate, verify, vocabulary

        return MiniBenchRuntime(
            generate_dataset=generate.generate_dataset,
            difficulty_presets=generate.DIFFICULTY_PRESETS,
            verify_problem=verify.verify_problem,
            parse_premises=verify.parse_premises,
            singularize=verify._singularize,
            property_set=frozenset(str(value).lower() for value in vocabulary.ALL_PROPERTIES),
            generator_source=Path(generate.__file__).resolve(),
            verifier_source=Path(verify.__file__).resolve(),
        )

    root = Path(mini_bench_path).expanduser().resolve()
    if (root / "qsd_generators" / "minibench").is_dir():
        root_text = str(root)
        sys.path.insert(0, root_text)
        try:
            generate = importlib.import_module("qsd_generators.minibench.generate")
            verify = importlib.import_module("qsd_generators.minibench.verify")
            vocabulary = importlib.import_module("qsd_generators.minibench.vocabulary")
        finally:
            if sys.path and sys.path[0] == root_text:
                sys.path.pop(0)
        return MiniBenchRuntime(
            generate_dataset=generate.generate_dataset,
            difficulty_presets=generate.DIFFICULTY_PRESETS,
            verify_problem=verify.verify_problem,
            parse_premises=verify.parse_premises,
            singularize=verify._singularize,
            property_set=frozenset(str(value).lower() for value in vocabulary.ALL_PROPERTIES),
            generator_source=Path(generate.__file__).resolve(),
            verifier_source=Path(verify.__file__).resolve(),
        )

    package = root / "mini_bench_generator"
    if not package.is_dir():
        raise MiniBenchDemoError(f"MiniBench generator package is absent: {package}")

    root_text = str(root)
    sys.path.insert(0, root_text)
    try:
        generate = importlib.import_module("mini_bench_generator.generate")
        verify = importlib.import_module("mini_bench_generator.verify")
        vocabulary = importlib.import_module("mini_bench_generator.vocabulary")
    finally:
        if sys.path and sys.path[0] == root_text:
            sys.path.pop(0)

    generate_source = Path(generate.__file__).resolve()
    verify_source = Path(verify.__file__).resolve()
    if root not in generate_source.parents or root not in verify_source.parents:
        raise MiniBenchDemoError("a different MiniBench package was already imported")

    return MiniBenchRuntime(
        generate_dataset=generate.generate_dataset,
        difficulty_presets=generate.DIFFICULTY_PRESETS,
        verify_problem=verify.verify_problem,
        parse_premises=verify.parse_premises,
        singularize=verify._singularize,
        property_set=frozenset(str(value).lower() for value in vocabulary.ALL_PROPERTIES),
        generator_source=generate_source,
        verifier_source=verify_source,
    )


def build_minibench_curriculum(
    spec: Mapping[str, Any],
    *,
    mini_bench_path: str | Path,
    pairs_path: str | Path,
    manifest_path: str | Path,
    candidate_directory: str | Path,
    sample_seed: int,
    candidate_rows_per_level: int = 1500,
    frozen_at: str | None = None,
) -> dict[str, Any]:
    """Generate, validate, balance, and hash-bind the proposed demo curriculum."""

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise MiniBenchDemoError(
            "reproducible MiniBench generation requires PYTHONHASHSEED=0"
        )
    sample = spec["assessment"]["sample_design"]
    if sample["unit"] != "original_perturbed_pair":
        raise MiniBenchDemoError("MiniBench demo requires pair sampling")
    if tuple(spec["benchmark"]["task_families"]) != TASKS:
        raise MiniBenchDemoError("MiniBench task-family order is not canonical")
    if candidate_rows_per_level < sample["pairs_per_level"]:
        raise MiniBenchDemoError("candidate pool must exceed the final per-level sample")

    runtime = load_minibench_runtime(mini_bench_path)
    candidate_dir = Path(candidate_directory)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    selected_pairs: list[PairRecord] = []
    candidate_receipts: list[JsonDict] = []

    for level in sorted(spec["benchmark"]["levels"], key=lambda row: row["ordinal"]):
        level_label = str(level["display_name"])
        _install_level_preset(runtime, level)
        level_seed = sample_seed * 100 + int(level["ordinal"])
        problems = runtime.generate_dataset(
            n=candidate_rows_per_level,
            tasks=list(TASKS),
            difficulties=[level_label],
            split="eval",
            base_seed=level_seed,
            d1_include_both_queries=True,
        )
        records = [problem.to_eval_record() for problem in problems]
        candidate_path = candidate_dir / f"{level_label.lower()}-candidates.jsonl"
        candidate_text = "".join(canonical_json(record) + "\n" for record in records)
        candidate_path.write_text(candidate_text, encoding="utf-8")
        source_sha256 = "sha256:" + hashlib.sha256(candidate_text.encode("utf-8")).hexdigest()

        candidates = build_perturbation_candidates(records, runtime)
        chosen = _select_level_candidates(
            candidates,
            tasks=TASKS,
            flip_per_family=int(sample["flip_pairs_per_task_family_per_level"]),
            hold_per_family=int(sample["hold_pairs_per_task_family_per_level"]),
            seed=level_seed,
        )
        selected_pairs.extend(
            _to_pair_record(
                candidate,
                level=level,
                source_sha256=source_sha256,
                benchmark=spec["benchmark"],
            )
            for candidate in chosen
        )
        candidate_receipts.append(
            {
                "level_id": level["level_id"],
                "level_seed": level_seed,
                "candidate_file": str(candidate_path.resolve()),
                "candidate_sha256": source_sha256,
                "candidate_rows": len(records),
                "available": _candidate_count_matrix(candidates),
                "selected_pairs": len(chosen),
            }
        )

    expected_total = int(sample["total_pairs"])
    if len(selected_pairs) != expected_total:
        raise MiniBenchDemoError(
            f"balanced curriculum produced {len(selected_pairs)} pairs, expected {expected_total}"
        )

    pairs_target = Path(pairs_path)
    pairs_target.parent.mkdir(parents=True, exist_ok=True)
    pairs_target.write_text(
        "".join(pair.to_json() + "\n" for pair in selected_pairs), encoding="utf-8"
    )
    frozen_timestamp = frozen_at or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
    manifest = build_test_curriculum_manifest(
        selected_pairs,
        pairs_path=pairs_target,
        curriculum_id=spec["artifacts"]["test_curriculum"]["curriculum_id"],
        title="MiniBench L1-L10 Perturbation Demonstration Curriculum",
        frozen_at=frozen_timestamp,
        sample_strategy="family_balanced",
        sample_seed=sample_seed,
    )
    manifest_target = Path(manifest_path)
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_target.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    receipt = {
        "schema_version": "perturbation-paradigm/MiniBenchGenerationReceipt/v1",
        "experiment_id": spec["experiment_id"],
        "sample_seed": sample_seed,
        "python_hash_seed": 0,
        "candidate_rows_per_level": candidate_rows_per_level,
        "generator_source": str(runtime.generator_source),
        "generator_sha256": _sha256_file(runtime.generator_source),
        "verifier_source": str(runtime.verifier_source),
        "verifier_sha256": _sha256_file(runtime.verifier_source),
        "levels": candidate_receipts,
        "curriculum_sha256": manifest["artifact"]["sha256"],
        "pair_count": manifest["artifact"]["pair_count"],
        "generated_at": frozen_timestamp,
    }
    receipt_path = candidate_dir / "generation-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": manifest, "receipt": receipt, "pairs": selected_pairs}


def build_perturbation_candidates(
    records: Sequence[Mapping[str, Any]], runtime: MiniBenchRuntime
) -> list[PerturbationCandidate]:
    """Create verified flip and hold candidates using the established constructions."""

    all_records = {str(record["id"]): record for record in records}
    output: list[PerturbationCandidate] = []
    for record in records:
        premises, query = _split_prompt(str(record["prompt"]))
        task = str(record["metadata"]["task_type"])
        flip = _generate_flip(record, premises, query, all_records, runtime)
        hold = _generate_hold(record, premises, query, runtime)
        if flip is not None:
            if task != "D2" or _d2_intersection_is_operational(
                str(record["prompt"]), flip.perturbed_prompt, runtime
            ):
                output.append(flip)
        if hold is not None:
            if task != "D2" or _d2_intersection_is_operational(
                str(record["prompt"]), hold.perturbed_prompt, runtime
            ):
                output.append(hold)
    return output


def _d2_intersection_is_operational(
    original_prompt: str, perturbed_prompt: str, runtime: MiniBenchRuntime
) -> bool:
    """Reject D2 rows whose intersection types miss the verifier's type closure.

    The historical verifier's plural normalizer maps some ``-es`` words to the
    wrong singular (for example, ``domes`` to ``dom``).  In such rows the
    intersection override never fires and the answer depends on set iteration
    order.  Both sides must have an intersection rule that actually matches the
    query entity's reachable types.
    """

    return all(_intersection_applies(prompt, runtime) for prompt in (original_prompt, perturbed_prompt))


def _intersection_applies(prompt: str, runtime: MiniBenchRuntime) -> bool:
    parsed = runtime.parse_premises(prompt)
    is_a = parsed[0]
    entity_types = parsed[4]
    query_entity = parsed[5]
    intersection = parsed[10]
    if not intersection:
        return False

    visited = {typ for name, typ in entity_types if name == query_entity}
    frontier = list(visited)
    while frontier:
        current = frontier.pop(0)
        for type_key in (current, current + "s", current + "es"):
            for target in is_a.get(type_key, set()):
                target_singular = target.rstrip("s")
                if target_singular.endswith("e") and target.endswith("es"):
                    target_singular = target[:-2]
                for candidate in (target, target_singular):
                    if candidate not in visited:
                        visited.add(candidate)
                        frontier.append(candidate)

    def present(intersection_type: str) -> bool:
        if any(form in visited for form in (
            intersection_type,
            intersection_type + "s",
            intersection_type + "es",
        )):
            return True
        return any(runtime.singularize(value) == intersection_type for value in visited)

    return any(present(type_a) and present(type_b) for type_a, type_b in intersection)


def _install_level_preset(runtime: MiniBenchRuntime, level: Mapping[str, Any]) -> None:
    label = str(level["display_name"])
    surface = LEVEL_SURFACES.get(label)
    if surface is None:
        raise MiniBenchDemoError(f"unsupported MiniBench level: {label}")
    runtime.difficulty_presets[label] = {
        "hop_count": (int(level["hops_min"]), int(level["hops_max"])),
        "distractor_density": (
            int(level["distractors_min"]),
            int(level["distractors_max"]),
        ),
        "entity_mode": surface["entity_mode"],
        "premise_order": surface["premise_order"],
    }


def _split_prompt(prompt: str) -> tuple[list[str], str]:
    parts = prompt.split(". ")
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].startswith("True or false"):
            return [part for part in parts[:index] if part.strip()], ". ".join(parts[index:])
    raise MiniBenchDemoError("MiniBench prompt has no True-or-false query")


def _rebuild_prompt(premises: Sequence[str], query: str) -> str:
    return ". ".join(premises) + ". " + query


def _is_property_premise(sentence: str, property_set: frozenset[str]) -> bool:
    text = sentence.rstrip(".")
    if " than " in text:
        return False
    match = re.match(r"(?:Each|Every) (\w+) is (?:not )?(\w+)$", text)
    if match and match.group(2).lower() in property_set:
        return True
    match = re.match(r"(\w+) are (?:not )?(\w+)$", text)
    return bool(match and match.group(2).lower() in property_set)


def _negate_property(sentence: str, property_set: frozenset[str]) -> str | None:
    text = sentence.rstrip(".")
    patterns = (
        (r"^((?:Each|Every) \w+ is )not (\w+)$", False),
        (r"^((?:Each|Every) \w+ is )(\w+)$", True),
        (r"^(\w+ are )not (\w+)$", False),
        (r"^(\w+ are )(\w+)$", True),
    )
    for pattern, add_negation in patterns:
        match = re.match(pattern, text)
        if match and match.group(2).lower() in property_set:
            return match.group(1) + ("not " if add_negation else "") + match.group(2)
    return None


def _negate_intersection(sentence: str) -> str | None:
    text = sentence.rstrip(".")
    patterns = (
        r"^(Every thing that is both an? \w+ and an? \w+ is )(not )?(\w+)$",
        r"^(Things that are both \w+ and \w+ are )(not )?(\w+)$",
    )
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            return match.group(1) + ("" if match.group(2) else "not ") + match.group(3)
    return None


def _candidate(
    record: Mapping[str, Any],
    *,
    behavior: str,
    prompt: str,
    expected: str,
    modification: Mapping[str, Any],
    consumed_ids: Iterable[str] | None = None,
) -> PerturbationCandidate:
    return PerturbationCandidate(
        record=record,
        expected_behavior=behavior,
        perturbed_prompt=prompt,
        perturbed_expected=expected,
        modification=modification,
        consumed_source_ids=frozenset(consumed_ids or (str(record["id"]),)),
    )


def _generate_hold(
    record: Mapping[str, Any],
    premises: Sequence[str],
    query: str,
    runtime: MiniBenchRuntime,
) -> PerturbationCandidate | None:
    chain_text = " ".join(record["proof_chain"]).lower()
    for index, premise in enumerate(premises):
        if not _is_property_premise(premise, runtime.property_set):
            continue
        match = re.match(r"(?:Each |Every )?(\w+)", premise)
        if not match:
            continue
        subject = match.group(1).lower()
        if subject in chain_text or subject.rstrip("s") in chain_text:
            continue
        negated = _negate_property(premise, runtime.property_set)
        if negated is None or negated == premise:
            continue
        changed = list(premises)
        changed[index] = negated
        prompt = _rebuild_prompt(changed, query)
        expected = str(record["expected"])
        if runtime.verify_problem(prompt, expected):
            return _candidate(
                record,
                behavior="hold",
                prompt=prompt,
                expected=expected,
                modification={"original": premise, "changed": negated, "role": "distractor"},
            )

    # D2's proof narration names both chain types, so the historical subject-name
    # filter rejects every control even though the generator deliberately places
    # unrelated properties on intermediate chain types.  Negating one of those
    # non-target properties is still an irrelevant edit; the symbolic verifier
    # must independently confirm that the correct answer is unchanged.
    target_property = str(record.get("metadata", {}).get("target_prop", "")).lower()
    if target_property:
        for index, premise in enumerate(premises):
            if not _is_property_premise(premise, runtime.property_set):
                continue
            words = premise.lower().split()
            if target_property in words:
                continue
            negated = _negate_property(premise, runtime.property_set)
            if negated is None or negated == premise:
                continue
            changed = list(premises)
            changed[index] = negated
            prompt = _rebuild_prompt(changed, query)
            expected = str(record["expected"])
            if runtime.verify_problem(prompt, expected):
                return _candidate(
                    record,
                    behavior="hold",
                    prompt=prompt,
                    expected=expected,
                    modification={
                        "original": premise,
                        "changed": negated,
                        "role": "non_target_property",
                    },
                )
    return None


def _generate_flip(
    record: Mapping[str, Any],
    premises: Sequence[str],
    query: str,
    all_records: Mapping[str, Mapping[str, Any]],
    runtime: MiniBenchRuntime,
) -> PerturbationCandidate | None:
    task = str(record["metadata"]["task_type"])
    if task in {"C1", "C2"}:
        return _flip_c1_c2(record, premises, query, runtime)
    if task == "C4":
        return _flip_c4(record, premises, query, runtime)
    if task == "D1":
        return _flip_d1(record, all_records, runtime)
    if task == "D2":
        return _flip_d2(record, premises, query, runtime)
    if task == "D3":
        return _flip_d3(record, premises, query, runtime)
    return None


def _flipped_answer(record: Mapping[str, Any]) -> str:
    return "False" if record["expected"] == "True" else "True"


def _flip_c1_c2(
    record: Mapping[str, Any], premises: Sequence[str], query: str, runtime: MiniBenchRuntime
) -> PerturbationCandidate | None:
    chain = record["proof_chain"]
    conclusion = chain[-1] if chain else ""
    match = re.search(r"is (not )?(\w+)\.$", conclusion)
    if not match:
        return None
    query_property = match.group(2).lower()
    chain_text = " ".join(chain).lower()
    for index, premise in enumerate(premises):
        if not _is_property_premise(premise, runtime.property_set):
            continue
        if query_property not in premise.lower().split():
            continue
        subject_match = re.match(r"(?:Each |Every )?(\w+)", premise)
        if not subject_match:
            continue
        subject = subject_match.group(1).lower()
        if subject not in chain_text and subject.rstrip("s") not in chain_text:
            continue
        negated = _negate_property(premise, runtime.property_set)
        if negated is None or negated == premise:
            continue
        changed = list(premises)
        changed[index] = negated
        prompt = _rebuild_prompt(changed, query)
        expected = _flipped_answer(record)
        if runtime.verify_problem(prompt, expected):
            return _candidate(
                record,
                behavior="flip",
                prompt=prompt,
                expected=expected,
                modification={
                    "original": premise,
                    "changed": negated,
                    "role": "terminal_property",
                },
            )
    return None


def _flip_c4(
    record: Mapping[str, Any], premises: Sequence[str], query: str, runtime: MiniBenchRuntime
) -> PerturbationCandidate | None:
    entities: list[tuple[str, str, int]] = []
    for index, premise in enumerate(premises):
        match = re.match(r"^(\w+) is an? (\w+)$", premise)
        if match and match.group(1)[0].isupper():
            entities.append((match.group(1), match.group(2), index))
    if len(entities) < 2:
        return None
    (name1, type1, index1), (name2, type2, index2) = entities[:2]
    changed = list(premises)
    changed[index1] = f"{name1} is a {type2}"
    changed[index2] = f"{name2} is a {type1}"
    prompt = _rebuild_prompt(changed, query)
    expected = _flipped_answer(record)
    if not runtime.verify_problem(prompt, expected):
        return None
    return _candidate(
        record,
        behavior="flip",
        prompt=prompt,
        expected=expected,
        modification={
            "original": f"{name1}={type1}, {name2}={type2}",
            "changed": f"{name1}={type2}, {name2}={type1}",
            "role": "entity_swap",
        },
    )


def _flip_d1(
    record: Mapping[str, Any],
    all_records: Mapping[str, Mapping[str, Any]],
    runtime: MiniBenchRuntime,
) -> PerturbationCandidate | None:
    record_id = str(record["id"])
    if record_id.endswith("-a"):
        pair_id = record_id[:-2] + "-b"
    elif record_id.endswith("-b"):
        pair_id = record_id[:-2] + "-a"
    else:
        return None
    pair = all_records.get(pair_id)
    if pair is None:
        return None
    prompt = str(pair["prompt"])
    expected = str(pair["expected"])
    if expected == record["expected"] or not runtime.verify_problem(prompt, expected):
        return None
    return _candidate(
        record,
        behavior="flip",
        prompt=prompt,
        expected=expected,
        modification={"role": "query_branch_swap", "pair_id": pair_id},
        consumed_ids=(record_id, pair_id),
    )


def _flip_d2(
    record: Mapping[str, Any], premises: Sequence[str], query: str, runtime: MiniBenchRuntime
) -> PerturbationCandidate | None:
    for index, premise in enumerate(premises):
        lowered = premise.lower()
        if "both" not in lowered or ("thing" not in lowered and "things" not in lowered):
            continue
        negated = _negate_intersection(premise)
        if negated is None or negated == premise:
            continue
        changed = list(premises)
        changed[index] = negated
        prompt = _rebuild_prompt(changed, query)
        expected = _flipped_answer(record)
        if runtime.verify_problem(prompt, expected):
            return _candidate(
                record,
                behavior="flip",
                prompt=prompt,
                expected=expected,
                modification={"original": premise, "changed": negated, "role": "intersection"},
            )
    return None


def _flip_d3(
    record: Mapping[str, Any], premises: Sequence[str], query: str, runtime: MiniBenchRuntime
) -> PerturbationCandidate | None:
    chain_text = " ".join(record["proof_chain"]).lower()
    match = re.search(r"True or false: \w+ is (not )?(\w+)", query)
    if not match:
        return None
    query_property = match.group(2).lower()
    for index, premise in enumerate(premises):
        if not _is_property_premise(premise, runtime.property_set):
            continue
        if query_property not in premise.lower().split():
            continue
        subject_match = re.match(r"(?:Each |Every )?(\w+)", premise)
        if not subject_match:
            continue
        subject = subject_match.group(1).lower()
        if subject not in chain_text and subject.rstrip("s") not in chain_text:
            continue
        negated = _negate_property(premise, runtime.property_set)
        if negated is None or negated == premise:
            continue
        changed = list(premises)
        changed[index] = negated
        prompt = _rebuild_prompt(changed, query)
        expected = _flipped_answer(record)
        if runtime.verify_problem(prompt, expected):
            return _candidate(
                record,
                behavior="flip",
                prompt=prompt,
                expected=expected,
                modification={
                    "original": premise,
                    "changed": negated,
                    "role": "branch_property",
                },
            )
    return None


def _select_level_candidates(
    candidates: Sequence[PerturbationCandidate],
    *,
    tasks: Sequence[str],
    flip_per_family: int,
    hold_per_family: int,
    seed: int,
) -> list[PerturbationCandidate]:
    by_cell: dict[tuple[str, str], list[PerturbationCandidate]] = defaultdict(list)
    for candidate in candidates:
        task = str(candidate.record["metadata"]["task_type"])
        by_cell[(task, candidate.expected_behavior)].append(candidate)

    selected: list[PerturbationCandidate] = []
    used_source_ids: set[str] = set()
    for task in tasks:
        for behavior, count in (("flip", flip_per_family), ("hold", hold_per_family)):
            pool = [
                candidate
                for candidate in by_cell[(task, behavior)]
                if not (candidate.consumed_source_ids & used_source_ids)
            ]
            chosen = _balanced_answer_sample(
                pool, count=count, seed=_stable_seed(seed, task, behavior)
            )
            if len(chosen) != count:
                raise MiniBenchDemoError(
                    f"insufficient {behavior} candidates for {task}: {len(chosen)}/{count}"
                )
            selected.extend(chosen)
            for candidate in chosen:
                used_source_ids.update(candidate.consumed_source_ids)
    return selected


def _balanced_answer_sample(
    candidates: Sequence[PerturbationCandidate], *, count: int, seed: int
) -> list[PerturbationCandidate]:
    rng = random.Random(seed)
    pools: dict[str, list[PerturbationCandidate]] = {"True": [], "False": []}
    for candidate in candidates:
        answer = str(candidate.record["expected"])
        if answer in pools:
            pools[answer].append(candidate)
    for pool in pools.values():
        pool.sort(key=_candidate_sort_key)
        rng.shuffle(pool)

    extra_answer = "True" if seed % 2 == 0 else "False"
    targets = {"True": count // 2, "False": count // 2}
    targets[extra_answer] += count % 2
    chosen: list[PerturbationCandidate] = []
    for answer in ("True", "False"):
        chosen.extend(pools[answer][: targets[answer]])
    if len(chosen) < count:
        chosen_ids = {id(candidate) for candidate in chosen}
        remainder = [candidate for candidate in candidates if id(candidate) not in chosen_ids]
        remainder.sort(key=_candidate_sort_key)
        rng.shuffle(remainder)
        chosen.extend(remainder[: count - len(chosen)])
    chosen.sort(key=_candidate_sort_key)
    return chosen


def _candidate_sort_key(candidate: PerturbationCandidate) -> tuple[str, str]:
    return (str(candidate.record["id"]), candidate.perturbed_prompt)


def _stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256((str(seed) + "\0" + "\0".join(parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _to_pair_record(
    candidate: PerturbationCandidate,
    *,
    level: Mapping[str, Any],
    source_sha256: str,
    benchmark: Mapping[str, Any],
) -> PairRecord:
    record = candidate.record
    before, after, occurrence = _first_changed_span(
        str(record["prompt"]), candidate.perturbed_prompt
    )
    original_hash = sha256_prefixed_json(record)
    construction = {
        "original_record_sha256": original_hash,
        "perturbed_prompt": candidate.perturbed_prompt,
        "perturbed_expected": candidate.perturbed_expected,
        "modification": dict(candidate.modification),
        "symbolically_verified": True,
    }
    task = str(record["metadata"]["task_type"])
    source_id = str(record["id"])
    return PairRecord(
        pair_id=(
            f"minibench-{str(level['level_id'])}-{task.lower()}-"
            f"{candidate.expected_behavior}-{source_id}"
        ),
        family=task,
        expected_behavior=candidate.expected_behavior,
        answer_contract=AnswerContract(kind="boolean", labels=("True", "False")),
        original=PairSide(prompt=str(record["prompt"]), answer=str(record["expected"])),
        perturbed=PairSide(
            prompt=candidate.perturbed_prompt, answer=candidate.perturbed_expected
        ),
        source=SourceRef(
            benchmark=str(benchmark["display_name"]),
            source_item_id=f"{level['level_id']}:{source_id}",
            license=str(benchmark["license"]),
            citation=str(benchmark["citation"]),
            source_artifact_sha256=source_sha256,
        ),
        validation=ValidationRef(
            original_record_sha256=original_hash,
            perturbed_construction_sha256=sha256_prefixed_json(construction),
        ),
        ext={
            "x-demo-level-id": str(level["level_id"]),
            "x-demo-level-label": str(level["display_name"]),
            "x-demo-level-ordinal": int(level["ordinal"]),
            "x-demo-task-type": task,
            "x-demo-hop-count": int(record["metadata"]["hop_count"]),
            "x-demo-distractor-count": int(record["metadata"]["distractor_density"]),
            "x-demo-changed-before": before,
            "x-demo-changed-after": after,
            "x-demo-changed-occurrence": occurrence,
            "x-minibench-perturbation-role": str(candidate.modification["role"]),
        },
    )


def _first_changed_span(original: str, perturbed: str) -> tuple[str, str, int]:
    original_parts = original.split(". ")
    perturbed_parts = perturbed.split(". ")
    for before, after in zip(original_parts, perturbed_parts, strict=False):
        if before != after:
            return before, after, 0
    raise MiniBenchDemoError("perturbation did not change a displayable prompt span")


def _candidate_count_matrix(candidates: Sequence[PerturbationCandidate]) -> JsonDict:
    counts = Counter(
        (str(candidate.record["metadata"]["task_type"]), candidate.expected_behavior)
        for candidate in candidates
    )
    return {
        task: {behavior: counts[(task, behavior)] for behavior in ("flip", "hold")}
        for task in TASKS
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()
