# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../LICENSE.

"""Command-line interface (`qsd-gen`) for QSD-backed synthetic curricula and counterfactual pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from perturbation_paradigm.records import PairRecord

from .minibench import generate_minibench_pairs
from .staged import (
    build_deranged_codebook,
    generate_boolq_counterfactual_pairs,
    generate_conditional_mcq_pairs,
    generate_horn_curriculum_and_pairs,
    generate_kinship_chains_and_pairs,
)


def _write_jsonl(path: Path, dicts: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for obj in dicts:
            fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _write_pairs(path: Path, pairs: Iterable[PairRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(pair.to_json() + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="family", required=True)

    p_mb = sub.add_parser("minibench", help="Generate MiniBench strict-flip PairRecord/v1 pairs")
    p_mb.add_argument("--difficulty", default="L3", choices=["L1", "L2", "L3", "L4", "L5"])
    p_mb.add_argument("--per-task", type=int, default=4)
    p_mb.add_argument("--include-holds", action="store_true")
    p_mb.add_argument("--seed", type=int, default=42)
    p_mb.add_argument("--output", type=Path, required=True)

    p_horn = sub.add_parser("horn", help="Generate QSD Horn CWA or OWA/Stratified-NAF items & pairs")
    p_horn.add_argument("--policy", default="closed_binary", choices=["closed_binary", "open_ternary"])
    p_horn.add_argument("--include-naf", action="store_true")
    p_horn.add_argument("--count", type=int, default=12)
    p_horn.add_argument("--seed", type=int, default=7)
    p_horn.add_argument("--curriculum-out", type=Path, required=True)
    p_horn.add_argument("--pairs-out", type=Path, required=True)

    p_kin = sub.add_parser("kinship", help="Generate QSD CLUTRR strict-uniqueness chains & pairs")
    p_kin.add_argument("--style", default="coded", choices=["coded", "natural"])
    p_kin.add_argument("--per-depth", type=int, default=4)
    p_kin.add_argument("--codebook-seed", default="clutrr_v2_codebook_seed_001")
    p_kin.add_argument("--seed", type=int, default=11)
    p_kin.add_argument("--curriculum-out", type=Path, required=True)
    p_kin.add_argument("--pairs-out", type=Path, required=True)

    p_cond = sub.add_parser("conditional", help="Generate QSD LogiQA Part B 4-way MCQs & pairs")
    p_cond.add_argument("--count", type=int, default=12)
    p_cond.add_argument("--seed", type=int, default=19)
    p_cond.add_argument("--curriculum-out", type=Path, required=True)
    p_cond.add_argument("--pairs-out", type=Path, required=True)

    p_boolq = sub.add_parser("boolq", help="Audit & emit BoolQ Part B counterfactual pairs")
    p_boolq.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.family == "minibench":
        pairs = generate_minibench_pairs(
            difficulty=args.difficulty,
            per_task=args.per_task,
            include_holds=args.include_holds,
            seed=args.seed,
        )
        n = _write_pairs(args.output, pairs)
        print(json.dumps({"family": "minibench", "pairs": n, "output": str(args.output)}))
    elif args.family == "horn":
        rows, pairs = generate_horn_curriculum_and_pairs(
            policy_mode=args.policy,
            include_naf=args.include_naf,
            n_theories=args.count,
            seed=args.seed,
        )
        nr = _write_jsonl(args.curriculum_out, (r.to_dict() for r in rows))
        np = _write_pairs(args.pairs_out, pairs)
        print(json.dumps({"family": "horn", "curriculum": nr, "pairs": np}))
    elif args.family == "kinship":
        cb = build_deranged_codebook(args.codebook_seed)
        rows, pairs = generate_kinship_chains_and_pairs(
            per_depth=args.per_depth, style=args.style, codebook=cb, seed=args.seed
        )
        nr = _write_jsonl(args.curriculum_out, (r.to_dict() for r in rows))
        np = _write_pairs(args.pairs_out, pairs)
        print(json.dumps({"family": "kinship", "curriculum": nr, "pairs": np, "codebook_sha256": cb.sha256()}))
    elif args.family == "conditional":
        rows, pairs = generate_conditional_mcq_pairs(n_items=args.count, seed=args.seed)
        nr = _write_jsonl(args.curriculum_out, (r.to_dict() for r in rows))
        np = _write_pairs(args.pairs_out, pairs)
        print(json.dumps({"family": "conditional", "curriculum": nr, "pairs": np}))
    elif args.family == "boolq":
        pairs = generate_boolq_counterfactual_pairs()
        np = _write_pairs(args.output, pairs)
        print(json.dumps({"family": "boolq", "pairs": np, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
