"""CLI entry point for generating ConvergeMini / DivergeMini datasets."""

import argparse
import json
import random
import sys
from pathlib import Path

from .types import Problem
from .converge import generate_c1, generate_c2, generate_c4
from .diverge import generate_d1, generate_d2, generate_d3
from .vocabulary import VOCAB_FAMILIES

# Difficulty presets
DIFFICULTY_PRESETS = {
    "L1": {"hop_count": (1, 2), "distractor_density": (0, 2), "entity_mode": "single", "premise_order": "chain_first"},
    "L2": {"hop_count": (2, 3), "distractor_density": (2, 5), "entity_mode": "single", "premise_order": "shuffled"},
    "L3": {"hop_count": (3, 4), "distractor_density": (5, 10), "entity_mode": "dual", "premise_order": "shuffled"},
    "L4": {"hop_count": (4, 5), "distractor_density": (10, 15), "entity_mode": "dual", "premise_order": "shuffled"},
    "L5": {"hop_count": (5, 5), "distractor_density": (15, 15), "entity_mode": "dual", "premise_order": "chain_last"},
}

TASK_GENERATORS = {
    "C1": generate_c1,
    "C2": generate_c2,
    "C4": generate_c4,
    "D1": generate_d1,
    "D2": generate_d2,
    "D3": generate_d3,
}

CONVERGENT_TASKS = ["C1", "C2", "C4"]
DIVERGENT_TASKS = ["D1", "D2", "D3"]
ALL_TASKS = CONVERGENT_TASKS + DIVERGENT_TASKS


def generate_problem(
    task_type: str,
    difficulty: str,
    seed: int,
    problem_id: str,
) -> list[Problem]:
    """Generate one problem (or a pair for D1) with the given parameters."""
    rng = random.Random(seed)
    preset = DIFFICULTY_PRESETS[difficulty]

    hop_lo, hop_hi = preset["hop_count"]
    dist_lo, dist_hi = preset["distractor_density"]

    hop_count = rng.randint(hop_lo, hop_hi)
    distractor_density = rng.randint(dist_lo, dist_hi)
    vocab_family = rng.choice(list(VOCAB_FAMILIES.keys()))
    negation = rng.choice([True, False])

    kwargs = {
        "hop_count": hop_count,
        "distractor_density": distractor_density,
        "vocab_family": vocab_family,
        "premise_order": preset["premise_order"],
        "seed": seed,
        "problem_id": problem_id,
    }

    if task_type == "C4":
        # C4 doesn't use entity_mode or negation
        kwargs.pop("vocab_family")  # Re-add with correct key
        result = generate_c4(
            hop_count=hop_count,
            distractor_density=min(distractor_density, hop_count),
            vocab_family=vocab_family,
            premise_order=preset["premise_order"],
            seed=seed,
            problem_id=problem_id,
        )
        result.metadata["difficulty"] = difficulty
        return [result]
    elif task_type in ("D1", "D2", "D3"):
        if task_type == "D1":
            result = generate_d1(
                hop_count=hop_count,
                distractor_density=distractor_density,
                vocab_family=vocab_family,
                entity_mode=preset["entity_mode"],
                premise_order=preset["premise_order"],
                seed=seed,
                problem_id=problem_id,
            )
            for p in result:
                p.metadata["difficulty"] = difficulty
            return result
        elif task_type == "D2":
            result = generate_d2(
                hop_count=hop_count,
                distractor_density=distractor_density,
                vocab_family=vocab_family,
                premise_order=preset["premise_order"],
                seed=seed,
                problem_id=problem_id,
            )
            result.metadata["difficulty"] = difficulty
            return [result]
        else:  # D3
            result = generate_d3(
                hop_count=hop_count,
                distractor_density=distractor_density,
                vocab_family=vocab_family,
                premise_order=preset["premise_order"],
                seed=seed,
                problem_id=problem_id,
            )
            result.metadata["difficulty"] = difficulty
            return [result]
    else:
        # C1, C2, C3
        gen_fn = TASK_GENERATORS[task_type]
        result = gen_fn(
            hop_count=hop_count,
            distractor_density=distractor_density,
            vocab_family=vocab_family,
            entity_mode=preset["entity_mode"],
            premise_order=preset["premise_order"],
            negation=negation,
            seed=seed,
            problem_id=problem_id,
        )
        result.metadata["difficulty"] = difficulty
        return [result]


def generate_dataset(
    n: int,
    tasks: list[str],
    difficulties: list[str],
    split: str = "train",
    base_seed: int = 42,
    task_weights: dict[str, float] | None = None,
    d1_include_both_queries: bool = False,
) -> list[Problem]:
    """Generate a mixed dataset of n problems.

    Args:
        task_weights: Optional per-task sampling weights (e.g., {"D3": 2.0}).
            Default weight is 1.0. D1 is automatically halved unless both
            queries are included.
        d1_include_both_queries: If True, include both query variants for D1
            problems (contrastive pairs for routing training).
    """
    rng = random.Random(base_seed)
    problems: list[Problem] = []
    idx = 0
    verification_failures = 0

    # Build weighted task list
    weights = task_weights or {}
    weighted_tasks = []
    for t in tasks:
        w = weights.get(t, 1.0)
        # D1 produces pairs — halve its weight unless both queries wanted
        if t == "D1" and not d1_include_both_queries:
            w *= 0.5
        # Add task proportionally (integer approximation)
        count = max(1, round(w * 2))
        weighted_tasks.extend([t] * count)

    while len(problems) < n:
        task = rng.choice(weighted_tasks)
        difficulty = rng.choice(difficulties)
        seed = rng.randint(0, 2**31)

        bench = "convergemini" if task in CONVERGENT_TASKS else "divergemini"
        pid = f"{split}-{bench[:2]}-{task.lower()}-{idx:04d}"

        try:
            result = generate_problem(task, difficulty, seed, pid)
            for p in result:
                p.metadata["split"] = split
                p.metadata["bench"] = bench
                if p.metadata.get("verification_failed"):
                    verification_failures += 1
                    continue
                problems.append(p)
                if len(problems) >= n:
                    break
        except (ValueError, IndexError) as e:
            # Rare edge case from sampling — skip and retry
            pass

        idx += 1

    if verification_failures > 0:
        print(f"Warning: {verification_failures} problems failed verification and were skipped.", file=sys.stderr)

    return problems


def main():
    parser = argparse.ArgumentParser(
        description="Generate ConvergeMini / DivergeMini reasoning problems."
    )
    parser.add_argument("-n", type=int, default=100, help="Number of problems to generate")
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS,
                        choices=ALL_TASKS, help="Task types to include")
    parser.add_argument("--difficulties", nargs="+", default=["L1", "L2", "L3", "L4"],
                        choices=list(DIFFICULTY_PRESETS.keys()),
                        help="Difficulty levels to include")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"],
                        help="Dataset split label")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output JSONL file (default: stdout)")
    parser.add_argument("--format", choices=["train", "eval"], default="train",
                        help="Output format: 'train' for pipeline-compatible, 'eval' for evaluation")
    parser.add_argument("--stats", action="store_true", help="Print generation statistics")

    args = parser.parse_args()

    problems = generate_dataset(
        n=args.n,
        tasks=args.tasks,
        difficulties=args.difficulties,
        split=args.split,
        base_seed=args.seed,
    )

    # Write output
    out = open(args.output, "w") if args.output else sys.stdout
    for p in problems:
        if args.format == "train":
            record = p.to_train_record()
        else:
            record = p.to_eval_record()
        out.write(json.dumps(record) + "\n")

    if args.output:
        out.close()

    # Stats
    if args.stats:
        from collections import Counter
        task_counts = Counter(p.metadata["task_type"] for p in problems)
        diff_counts = Counter(p.metadata.get("difficulty", "?") for p in problems)
        vocab_counts = Counter(p.metadata.get("vocab_family", "?") for p in problems)
        answer_counts = Counter(p.expected for p in problems)
        vfail = sum(1 for p in problems if p.metadata.get("verification_failed"))

        print(f"\n--- Generation Statistics ---", file=sys.stderr)
        print(f"Total problems: {len(problems)}", file=sys.stderr)
        print(f"Task types: {dict(task_counts)}", file=sys.stderr)
        print(f"Difficulties: {dict(diff_counts)}", file=sys.stderr)
        print(f"Vocab families: {dict(vocab_counts)}", file=sys.stderr)
        print(f"Answer balance: {dict(answer_counts)}", file=sys.stderr)
        print(f"Verification failures: {vfail}", file=sys.stderr)


if __name__ == "__main__":
    main()
