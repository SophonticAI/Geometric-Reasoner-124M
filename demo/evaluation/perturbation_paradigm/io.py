"""JSONL IO for eval-only PairRecord/v1 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .records import PairRecord, RecordValidationError


def load_pairs(path: str | Path) -> list[PairRecord]:
    records: list[PairRecord] = []
    seen: set[str] = set()
    for line_no, line in _iter_jsonl(path):
        try:
            record = PairRecord.from_dict(json.loads(line))
        except (json.JSONDecodeError, RecordValidationError, TypeError, ValueError) as exc:
            raise RecordValidationError(f"{path}:{line_no}: {exc}") from exc
        if record.pair_id in seen:
            raise RecordValidationError(f"{path}:{line_no}: duplicate pair_id {record.pair_id}")
        seen.add(record.pair_id)
        records.append(record)
    return records


def write_pairs(path: str | Path, records: Iterable[PairRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json())
            handle.write("\n")


def _iter_jsonl(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if line:
                yield line_no, line
