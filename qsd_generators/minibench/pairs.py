# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""Direct PairRecord/v1 counterfactual pair emitter for MiniBench (ConvergeMini & DivergeMini)."""

from __future__ import annotations

from typing import Sequence

from perturbation_paradigm.minibench_demo import (
    _select_level_candidates,
    _to_pair_record,
    build_perturbation_candidates,
    load_minibench_runtime,
)
from perturbation_paradigm.records import PairRecord, sha256_prefixed_json

from .generate import DIFFICULTY_PRESETS, generate_dataset
from .verify import verify_problem


LEVEL_ORDINALS = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5}


def generate_minibench_pairs(
    tasks: Sequence[str] = ("C1", "C2", "C4", "D1", "D2", "D3"),
    difficulty: str = "L3",
    per_task: int = 4,
    include_holds: bool = False,
    seed: int = 42,
) -> list[PairRecord]:
    """Generate symbolically verified MiniBench counterfactual `PairRecord/v1` pairs."""
    if difficulty not in DIFFICULTY_PRESETS:
        raise ValueError(f"Unsupported difficulty preset {difficulty!r}; choose from {sorted(DIFFICULTY_PRESETS)}")

    runtime = load_minibench_runtime(None)
    pool_size = max(per_task * len(tasks) * 14, 120)
    problems = generate_dataset(
        n=pool_size,
        tasks=list(tasks),
        difficulties=[difficulty],
        split="eval",
        base_seed=seed,
        d1_include_both_queries=True,
    )
    records = [p.to_eval_record() for p in problems if verify_problem(p.prompt, p.expected)]
    source_sha = sha256_prefixed_json({"seed": seed, "difficulty": difficulty, "count": len(records)})
    candidates = build_perturbation_candidates(records, runtime)
    chosen = _select_level_candidates(
        candidates,
        tasks=tuple(tasks),
        flip_per_family=per_task,
        hold_per_family=(per_task if include_holds else 0),
        seed=seed,
    )
    preset = DIFFICULTY_PRESETS[difficulty]
    level_meta = {
        "level_id": difficulty.lower(),
        "display_name": difficulty,
        "ordinal": LEVEL_ORDINALS.get(difficulty, 1),
        "hops_min": preset["hop_count"][0],
        "hops_max": preset["hop_count"][1],
    }
    benchmark_meta = {
        "display_name": "MiniBench",
        "license": "CC-BY-4.0",
        "citation": "Michels (2026), Sophontic's Geometric Reasoner",
    }
    return [
        _to_pair_record(cand, level=level_meta, source_sha256=source_sha, benchmark=benchmark_meta)
        for cand in chosen
    ]
