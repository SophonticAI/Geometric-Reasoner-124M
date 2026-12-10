"""Compare deterministic generation with archived raw and answer-event records."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .cli import MODELS, package_root


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parsed_answer(text: str) -> str | None:
    for answer in ("True", "False"):
        if f"### {answer}" in text:
            return answer
    stripped = text.strip()
    if stripped in {"True", "False"}:
        return stripped
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=[*sorted(MODELS), "all"], default="all"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="optional event limit for a quick smoke check",
    )
    parser.add_argument("--checkpoint", type=Path, help="checkpoint for a single --model")
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--base-model", type=Path)
    base.add_argument("--hf-cache", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.checkpoint and args.model == "all":
        parser.error("--checkpoint requires a single --model")
    root = package_root()
    models = sorted(MODELS) if args.model == "all" else [args.model]
    input_rows = read_jsonl(root / "fixtures/representative-60-pairs.input.jsonl")
    if args.limit is not None:
        input_rows = input_rows[: args.limit]

    report = {"schema_version": "lr-mlx-public/VerificationReport/v1", "models": {}}
    for model in models:
        expected_raw = {
            row["question_id"]: row["output"]
            for row in read_jsonl(root / f"fixtures/expected/{model}.raw.jsonl")
        }
        expected_events = {
            row["example_id"]: row
            for row in read_jsonl(root / f"fixtures/expected/{model}.answer-events.jsonl")
        }
        with tempfile.TemporaryDirectory(prefix=f"lr-mlx-verify-{model}-") as temporary:
            temporary_path = Path(temporary)
            bounded_input = temporary_path / "input.jsonl"
            bounded_output = temporary_path / "output.jsonl"
            with bounded_input.open("w", encoding="utf-8") as handle:
                for row in input_rows:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            command = [
                sys.executable,
                "-m",
                "lr_mlx_public.cli",
                "--model",
                model,
                "--input",
                str(bounded_input),
                "--output",
                str(bounded_output),
            ]
            for flag, value in (("--checkpoint", args.checkpoint), ("--base-model", args.base_model), ("--hf-cache", args.hf_cache)):
                if value is not None:
                    command.extend([flag, str(value.resolve())])
            completed = subprocess.run(command)
            if completed.returncode != 0:
                raise SystemExit(completed.returncode)
            observed_rows = read_jsonl(bounded_output)

        exact_raw_matches = 0
        parsed_event_matches = 0
        mismatches = []
        for row in observed_rows:
            question_id = row["question_id"]
            raw_ok = row["output"] == expected_raw[question_id]
            event_ok = (
                parsed_answer(row["output"])
                == expected_events[question_id]["parsed_answer"]
            )
            exact_raw_matches += int(raw_ok)
            parsed_event_matches += int(event_ok)
            if not (raw_ok and event_ok):
                mismatches.append(
                    {
                        "question_id": question_id,
                        "raw_exact": raw_ok,
                        "answer_event_exact": event_ok,
                    }
                )
        model_report = {
            "events": len(observed_rows),
            "exact_raw_output_matches": exact_raw_matches,
            "answer_event_prediction_matches": parsed_event_matches,
            "mismatches": mismatches,
        }
        report["models"][model] = model_report
        print(json.dumps({model: model_report}, indent=2))

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(item["mismatches"] for item in report["models"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
