#!/usr/bin/env python3
"""Score model outputs against expected answers.

Takes eval results (from eval_mini.py) and the original eval set,
extracts the model's answer, and computes accuracy broken down by
task type, difficulty, and vocab family.

Usage:
    python score.py --results m2_results.jsonl --eval convergemini_test.jsonl
    python score.py --results m1_results.jsonl --eval convergemini_test.jsonl --verbose
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def extract_answer(output_text: str) -> str | None:
    """Extract 'True' or 'False' from model output.

    Handles various formats:
    - Pipeline answer: "### True" / "### False"
    - Chain conclusion then answer: "Alex is happy.\nTrue"
    - Direct first-word answer: "True" / "False"

    Does NOT match "True" inside "True or false:" (question echo).
    Uses word boundary to avoid matching "True" in "Trueist" etc.
    """
    if not output_text:
        return None

    # Best signal: "### True" or "### False" (pipeline-trained format)
    # Word boundary prevents matching "Trueist", "Falsetto" etc.
    m = re.search(r"###\s*(True|False)\b", output_text)
    if m:
        return m.group(1)

    # Look for standalone True/False NOT preceded by "or " (which would be "True or false:")
    # and NOT followed by " or " (which would be "True or false:")
    m = re.search(r"(?<![Oo]r )\b(True|False)\b(?! or false)", output_text)
    if m:
        return m.group(1)

    return None


def score_results(
    results_path: Path,
    eval_path: Path,
    verbose: bool = False,
) -> dict:
    """Score model results against eval set. Returns metrics dict."""

    # Load eval set (ground truth)
    eval_by_id = {}
    with open(eval_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            eval_by_id[rec["id"]] = rec

    # Load results
    results = []
    with open(results_path) as f:
        for line in f:
            if not line.strip():
                continue
            results.append(json.loads(line))

    # Match results to eval records
    correct = 0
    total = 0
    no_answer = 0
    truncated = 0
    truncated_no_answer = 0
    by_task = defaultdict(lambda: {"correct": 0, "total": 0})
    by_difficulty = defaultdict(lambda: {"correct": 0, "total": 0})
    by_vocab = defaultdict(lambda: {"correct": 0, "total": 0})
    by_expected = defaultdict(lambda: {"correct": 0, "total": 0, "predicted": Counter()})

    for r in results:
        qid = r.get("question_id", "")
        ev = eval_by_id.get(qid)
        if ev is None:
            continue

        expected = ev["expected"]
        predicted = extract_answer(r.get("output", ""))
        meta = ev.get("metadata", {})
        task = meta.get("task_type", "?")
        diff = meta.get("difficulty", "?")
        vocab = meta.get("vocab_family", "?")

        # Answer failure detection
        output_tokens = r.get("output_tokens", 0)

        total += 1
        is_correct = predicted == expected

        if predicted is None:
            no_answer += 1
            # Distinguish: did the model hit its token limit, or just fail to produce an answer?
            # We detect "hit limit" by checking if output_tokens is near a round number (128, 256, 512)
            # that suggests the generation was cut off rather than ending naturally with EOS.
            eos_terminated = r.get("output", "").rstrip().endswith("<|endoftext|>")
            if not eos_terminated and output_tokens > 50:
                truncated_no_answer += 1

        if is_correct:
            correct += 1

        by_task[task]["total"] += 1
        by_difficulty[diff]["total"] += 1
        by_vocab[vocab]["total"] += 1
        by_expected[expected]["total"] += 1
        by_expected[expected]["predicted"][predicted or "None"] += 1
        if is_correct:
            by_task[task]["correct"] += 1
            by_difficulty[diff]["correct"] += 1
            by_vocab[vocab]["correct"] += 1
            by_expected[expected]["correct"] += 1

        if verbose:
            mark = "+" if is_correct else "-"
            print(f"  {mark} {qid}: expected={expected}, predicted={predicted}")
            if not is_correct:
                output_preview = r.get("output", "")[:200]
                print(f"    output: {output_preview}")

    accuracy = correct / total if total > 0 else 0.0

    # Answer failure warnings
    if no_answer > 0:
        na_pct = no_answer / total * 100
        print(f"WARNING: {no_answer}/{total} ({na_pct:.0f}%) outputs produced no extractable "
              f"True/False answer.", file=sys.stderr)
        if truncated_no_answer > 0:
            print(f"  Of these, {truncated_no_answer} appear to be output truncation "
                  f"(generation cut off before answer). Consider increasing --max-tokens "
                  f"or model SEQ_LEN.", file=sys.stderr)
        eos_failures = no_answer - truncated_no_answer
        if eos_failures > 0:
            print(f"  Of these, {eos_failures} terminated naturally (EOS) without an answer — "
                  f"model limitation, not truncation.", file=sys.stderr)

    metrics = {
        "total": total,
        "correct": correct,
        "no_answer": no_answer,
        "truncated_no_answer": truncated_no_answer,
        "accuracy": round(accuracy, 4),
        "by_expected_answer": {},
        "by_task_type": {},
        "by_difficulty": {},
        "by_vocab_family": {},
    }

    for expected_val, counts in sorted(by_expected.items()):
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        metrics["by_expected_answer"][expected_val] = {
            "correct": counts["correct"],
            "total": counts["total"],
            "accuracy": round(acc, 4),
            "predicted_distribution": dict(counts["predicted"]),
        }

    for key, counts in sorted(by_task.items()):
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        metrics["by_task_type"][key] = {
            "correct": counts["correct"],
            "total": counts["total"],
            "accuracy": round(acc, 4),
        }

    for key, counts in sorted(by_difficulty.items()):
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        metrics["by_difficulty"][key] = {
            "correct": counts["correct"],
            "total": counts["total"],
            "accuracy": round(acc, 4),
        }

    for key, counts in sorted(by_vocab.items()):
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        metrics["by_vocab_family"][key] = {
            "correct": counts["correct"],
            "total": counts["total"],
            "accuracy": round(acc, 4),
        }

    return metrics


def print_report(metrics: dict, model_label: str, bench_label: str):
    """Print a formatted evaluation report."""
    print(f"\n{'='*60}")
    print(f"  {model_label} on {bench_label}")
    print(f"{'='*60}")
    print(f"  Overall: {metrics['correct']}/{metrics['total']} = {metrics['accuracy']:.1%}")
    print(f"  No answer: {metrics['no_answer']}")
    if metrics.get('no_answer', 0) > 0:
        trunc = metrics.get('truncated_no_answer', 0)
        model_fail = metrics['no_answer'] - trunc
        if trunc > 0:
            print(f"  ⚠ Output truncation (no answer): {trunc}")
        if model_fail > 0:
            print(f"  Model produced no answer (EOS, not truncation): {model_fail}")
        completed = metrics['total'] - metrics['no_answer']
        if completed > 0:
            completed_acc = metrics['correct'] / completed
            print(f"  Accuracy among completed: {metrics['correct']}/{completed} = {completed_acc:.1%}")

    print(f"\n  By expected answer:")
    for ans, m in sorted(metrics.get("by_expected_answer", {}).items()):
        print(f"    Expected {ans}: {m['correct']}/{m['total']} = {m['accuracy']:.1%}")
        print(f"      Predicted: {m.get('predicted_distribution', {})}")

    print(f"\n  By task type:")
    for task, m in metrics["by_task_type"].items():
        print(f"    {task}: {m['correct']}/{m['total']} = {m['accuracy']:.1%}")

    print(f"\n  By difficulty:")
    for diff, m in sorted(metrics["by_difficulty"].items()):
        print(f"    {diff}: {m['correct']}/{m['total']} = {m['accuracy']:.1%}")

    print(f"\n  By vocab family:")
    for vocab, m in sorted(metrics["by_vocab_family"].items()):
        print(f"    {vocab}: {m['correct']}/{m['total']} = {m['accuracy']:.1%}")

    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Score Mini Bench results")
    parser.add_argument("--results", required=True, help="Model results JSONL")
    parser.add_argument("--eval", required=True, help="Eval set JSONL (ground truth)")
    parser.add_argument("--model-label", default="model", help="Label for the model")
    parser.add_argument("--bench-label", default="benchmark", help="Label for the benchmark")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--json", action="store_true", help="Output metrics as JSON")
    args = parser.parse_args()

    metrics = score_results(
        Path(args.results), Path(args.eval), verbose=args.verbose
    )

    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print_report(metrics, args.model_label, args.bench_label)


if __name__ == "__main__":
    main()
