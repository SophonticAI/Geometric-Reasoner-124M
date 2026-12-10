#!/usr/bin/env python3
"""Build a fixed one-pair-per-level-and-family verification surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cot-raw", type=Path, required=True)
    parser.add_argument("--coconut-raw", type=Path, required=True)
    parser.add_argument("--cot-events", type=Path, required=True)
    parser.add_argument("--coconut-events", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    index_rows = read_jsonl(args.index)
    selected_pairs: dict[tuple[int, str], str] = {}
    for row in index_rows:
        key = (int(row["level_ordinal"]), row["task_type"])
        selected_pairs.setdefault(key, row["pair_id"])
    if len(selected_pairs) != 60:
        raise SystemExit(f"expected 60 level/family cells, found {len(selected_pairs)}")
    pair_ids = set(selected_pairs.values())
    selected_index = [row for row in index_rows if row["pair_id"] in pair_ids]
    example_ids = {row["example_id"] for row in selected_index}
    selected_input = [row for row in read_jsonl(args.input) if row["id"] in example_ids]
    if len(selected_input) != 120:
        raise SystemExit(f"expected 120 events, found {len(selected_input)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected_dir = args.output_dir / "expected"
    expected_dir.mkdir(exist_ok=True)
    write_jsonl(args.output_dir / "representative-60-pairs.index.jsonl", selected_index)
    write_jsonl(args.output_dir / "representative-60-pairs.input.jsonl", selected_input)

    for label, raw_path, event_path in [
        ("cot-terminal", args.cot_raw, args.cot_events),
        ("coconut-foundation", args.coconut_raw, args.coconut_events),
    ]:
        raw = [row for row in read_jsonl(raw_path) if row["question_id"] in example_ids]
        events = []
        for row in read_jsonl(event_path):
            event_example_id = f"{row['pair_id']}-{row['side']}"
            index_match = next(
                (
                    item
                    for item in selected_index
                    if item["pair_id"] == row["pair_id"] and item["side"] == row["side"]
                ),
                None,
            )
            if index_match is not None:
                events.append(
                    {
                        "example_id": index_match["example_id"],
                        "pair_id": row["pair_id"],
                        "side": row["side"],
                        "level_ordinal": row["level_ordinal"],
                        "task_family": row["task_family"],
                        "parsed_answer": row["parsed_answer"],
                        "gold_answer": row["gold_answer"],
                        "correct": row["correct"],
                        "source_event_id": row["event_id"],
                    }
                )
        if len(raw) != 120 or len(events) != 120:
            raise SystemExit(
                f"{label}: expected 120 raw/events, found {len(raw)}/{len(events)}"
            )
        write_jsonl(expected_dir / f"{label}.raw.jsonl", raw)
        write_jsonl(expected_dir / f"{label}.answer-events.jsonl", events)


if __name__ == "__main__":
    main()
