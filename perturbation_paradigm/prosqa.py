"""ProsQA adapter for the eval-only Perturbation Paradigm engine."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, deque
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


PROSQA_CITATION = "hao2024coconut"
PROSQA_LICENSE = "MIT"


def load_raw_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"ProsQA raw source must be a JSON list: {path}")
    return [dict(item) for item in data]


def build_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str,
    source_artifact_sha256: str,
    max_per_family: int | None = None,
) -> list[PairRecord]:
    """Build F1/C1a/C1b ProsQA pairs from canonical raw records."""

    families = ("F1", "C1a", "C1b")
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
) -> PairRecord | None:
    symbols = _symbols(record)
    root = int(record["root"])
    target = int(record["target"])
    neg_target = int(record["neg_target"])
    edges = _edges(record)
    adj = _adjacency(edges)
    reachable = _reachable(adj, root)
    original_ok = target in reachable and neg_target not in reachable
    if not original_ok:
        return None

    if family == "F1":
        edit = _f1_edit(edges, root, target, neg_target, symbols)
        expected_behavior = "flip"
        original_answer = symbols[target]
        perturbed_answer = symbols[neg_target]
    elif family == "C1a":
        edit = _c1a_edit(edges, root, target, neg_target, symbols)
        expected_behavior = "hold"
        original_answer = perturbed_answer = symbols[target]
    elif family == "C1b":
        edit = _c1b_edit(edges, root, target, neg_target, symbols)
        expected_behavior = "hold"
        original_answer = perturbed_answer = symbols[target]
    else:
        raise ValueError(f"unknown ProsQA family: {family}")
    if edit is None:
        return None

    old_edge, new_edge, perturbed_edges = edit
    perturbed_adj = _adjacency(perturbed_edges)
    perturbed_reachable = _reachable(perturbed_adj, root)
    if expected_behavior == "flip":
        if target in perturbed_reachable or neg_target not in perturbed_reachable:
            return None
    else:
        if target not in perturbed_reachable or neg_target in perturbed_reachable:
            return None

    original_prompt = str(record["question"])
    perturbed_prompt = _replace_edge_sentence(
        original_prompt=original_prompt,
        old_edge=old_edge,
        new_edge=new_edge,
        symbols=symbols,
    )
    if perturbed_prompt is None:
        return None

    source_item_id = f"prosqa_{split}_{row_index:06d}"
    target_label = symbols[target]
    neg_label = symbols[neg_target]
    root_label = symbols[root]
    contract = AnswerContract(
        kind="choice_2",
        labels=(target_label, neg_label),
        surface_forms={
            target_label: (f"{root_label} is a {target_label}",),
            neg_label: (f"{root_label} is a {neg_label}",),
        },
    )
    original_record_sha = sha256_prefixed_text(canonical_json(dict(record)))
    construction_payload = {
        "family": family,
        "old_edge": list(old_edge),
        "new_edge": list(new_edge),
        "perturbed_edges": [list(edge) for edge in perturbed_edges],
        "expected_behavior": expected_behavior,
    }
    pair_id = f"{source_item_id}_{family.lower()}_{sha256_prefixed_json(construction_payload)[7:15]}"
    return PairRecord(
        pair_id=pair_id,
        family=_family_name(family),
        expected_behavior=expected_behavior,
        answer_contract=contract,
        original=PairSide(prompt=original_prompt, answer=original_answer),
        perturbed=PairSide(prompt=perturbed_prompt, answer=perturbed_answer),
        source=SourceRef(
            benchmark="prosqa",
            source_item_id=source_item_id,
            license=PROSQA_LICENSE,
            citation=PROSQA_CITATION,
            source_artifact_sha256=source_artifact_sha256,
        ),
        validation=ValidationRef(
            original_record_sha256=original_record_sha,
            perturbed_construction_sha256=sha256_prefixed_json(construction_payload),
        ),
        ext={
            "x-prosqa-family": family,
            "x-prosqa-root": root_label,
            "x-prosqa-target": target_label,
            "x-prosqa-neg-target": neg_label,
        },
    )


def _family_name(family: str) -> str:
    return {
        "F1": "topology_flip",
        "C1a": "unreachable_subgraph_control",
        "C1b": "reachable_deadend_control",
    }[family]


def _symbols(record: Mapping[str, Any]) -> list[str]:
    symbols = record.get("idx_to_symbol")
    if isinstance(symbols, list):
        return [str(symbol) for symbol in symbols]
    if isinstance(symbols, Mapping):
        return [str(symbols[str(idx)]) for idx in range(len(symbols))]
    raise ValueError("ProsQA record missing idx_to_symbol")


def _edges(record: Mapping[str, Any]) -> list[tuple[int, int]]:
    return [(int(src), int(dst)) for src, dst in record.get("edges") or ()]


def _adjacency(edges: Iterable[tuple[int, int]]) -> dict[int, list[int]]:
    adj: dict[int, list[int]] = {}
    for src, dst in edges:
        adj.setdefault(src, []).append(dst)
    return adj


def _reachable(adj: Mapping[int, list[int]], root: int) -> set[int]:
    visited = {root}
    queue: deque[int] = deque([root])
    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _all_simple_paths(
    adj: Mapping[int, list[int]], start: int, end: int, *, max_depth: int = 16
) -> list[list[int]]:
    paths: list[list[int]] = []
    stack: list[tuple[int, list[int]]] = [(start, [start])]
    while stack:
        node, path = stack.pop()
        if len(path) > max_depth:
            continue
        if node == end:
            paths.append(path)
            continue
        for nxt in adj.get(node, ()):
            if nxt not in path:
                stack.append((nxt, [*path, nxt]))
    return paths


def _f1_edit(
    edges: list[tuple[int, int]],
    root: int,
    target: int,
    neg_target: int,
    symbols: list[str],
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]] | None:
    adj = _adjacency(edges)
    paths = _all_simple_paths(adj, root, target)
    if not paths:
        return None
    path_edge_counts: Counter[tuple[int, int]] = Counter()
    for path in paths:
        path_edge_counts.update((path[i], path[i + 1]) for i in range(len(path) - 1))
    cut_edges = [
        edge for edge, count in path_edge_counts.items() if count == len(paths) and edge[1] != neg_target
    ]
    for old_edge in cut_edges:
        new_edge = (old_edge[0], neg_target)
        edited = _replace_edge(edges, old_edge, new_edge)
        if edited and _edge_sentence(new_edge, symbols) not in _edge_sentences(edges, symbols):
            return old_edge, new_edge, edited
    return None


def _c1a_edit(
    edges: list[tuple[int, int]],
    root: int,
    target: int,
    neg_target: int,
    symbols: list[str],
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]] | None:
    reachable = _reachable(_adjacency(edges), root)
    for old_edge in edges:
        if old_edge[0] in reachable:
            continue
        edit = _try_control_replacements(edges, old_edge, root, target, neg_target, symbols)
        if edit is not None:
            return edit
    return None


def _c1b_edit(
    edges: list[tuple[int, int]],
    root: int,
    target: int,
    neg_target: int,
    symbols: list[str],
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]] | None:
    adj = _adjacency(edges)
    reachable = _reachable(adj, root)
    path_edges = {
        (path[i], path[i + 1])
        for path in _all_simple_paths(adj, root, target)
        for i in range(len(path) - 1)
    }
    for old_edge in edges:
        if old_edge[0] not in reachable or old_edge in path_edges:
            continue
        edit = _try_control_replacements(edges, old_edge, root, target, neg_target, symbols)
        if edit is not None:
            return edit
    return None


def _try_control_replacements(
    edges: list[tuple[int, int]],
    old_edge: tuple[int, int],
    root: int,
    target: int,
    neg_target: int,
    symbols: list[str],
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]] | None:
    existing_sentences = _edge_sentences(edges, symbols)
    for dst in range(len(symbols)):
        if dst in {old_edge[0], old_edge[1], root, target, neg_target}:
            continue
        new_edge = (old_edge[0], dst)
        if _edge_sentence(new_edge, symbols) in existing_sentences:
            continue
        edited = _replace_edge(edges, old_edge, new_edge)
        if edited is None:
            continue
        reachable = _reachable(_adjacency(edited), root)
        if target in reachable and neg_target not in reachable:
            return old_edge, new_edge, edited
    return None


def _replace_edge(
    edges: list[tuple[int, int]],
    old_edge: tuple[int, int],
    new_edge: tuple[int, int],
) -> list[tuple[int, int]] | None:
    edited: list[tuple[int, int]] = []
    replaced = False
    for edge in edges:
        if edge == old_edge and not replaced:
            edited.append(new_edge)
            replaced = True
        else:
            edited.append(edge)
    return edited if replaced else None


def _edge_sentences(edges: Iterable[tuple[int, int]], symbols: list[str]) -> set[str]:
    return {_edge_sentence(edge, symbols) for edge in edges}


def _edge_sentence(edge: tuple[int, int], symbols: list[str]) -> str:
    src, dst = edge
    src_name = symbols[src]
    dst_name = symbols[dst]
    if src_name[:1].isupper():
        return f"{src_name} is a {dst_name}"
    return f"Every {src_name} is a {dst_name}"


def _replace_edge_sentence(
    *,
    original_prompt: str,
    old_edge: tuple[int, int],
    new_edge: tuple[int, int],
    symbols: list[str],
) -> str | None:
    old_sentence = _edge_sentence(old_edge, symbols)
    new_sentence = _edge_sentence(new_edge, symbols)
    parts = original_prompt.split(". ")
    matches = [idx for idx, part in enumerate(parts) if part.rstrip(".") == old_sentence]
    if len(matches) != 1:
        return None
    if any(part.rstrip(".") == new_sentence for part in parts):
        return None
    parts[matches[0]] = new_sentence
    return ". ".join(parts)


def summarize_pairs(pairs: Iterable[PairRecord]) -> dict[str, Any]:
    pair_list = list(pairs)
    by_family = Counter(pair.family for pair in pair_list)
    by_behavior = Counter(pair.expected_behavior for pair in pair_list)
    return {
        "n_pairs": len(pair_list),
        "by_family": dict(sorted(by_family.items())),
        "by_expected_behavior": dict(sorted(by_behavior.items())),
        "schema_version": "perturbation-paradigm/PairRecord/v1",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build eval-only ProsQA PairRecord/v1 pairs.")
    parser.add_argument("--input", required=True, help="Path to prosqa_{split}.json")
    parser.add_argument("--split", required=True, help="Split label, e.g. valid or test")
    parser.add_argument("--output", required=True, help="Output PairRecord/v1 JSONL")
    parser.add_argument("--manifest", default=None, help="Optional JSON manifest path")
    parser.add_argument("--max-per-family", type=int, default=None)
    args = parser.parse_args(argv)

    source_path = Path(args.input)
    records = load_raw_records(source_path)
    source_hash = source_sha256(source_path)
    pairs = build_pairs(
        records,
        split=args.split,
        source_artifact_sha256=source_hash,
        max_per_family=args.max_per_family,
    )
    write_pairs(args.output, pairs)
    summary = summarize_pairs(pairs)
    manifest = {
        "artifact": str(Path(args.output)),
        "builder": "perturbation_paradigm.prosqa.build_pairs",
        "source": str(source_path),
        "source_artifact_sha256": source_hash,
        "split": args.split,
        "max_per_family": args.max_per_family,
        "summary": summary,
    }
    if args.manifest:
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
