"""Closed eval-only PairRecord/v1 schema for the Perturbation Paradigm."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping


JsonDict = dict[str, Any]

SCHEMA_VERSION = "perturbation-paradigm/PairRecord/v1"
EXPECTED_BEHAVIORS = frozenset({"flip", "hold"})
ANSWER_KINDS = frozenset({"boolean", "choice_2", "choice_k"})
KNOWN_PAIR_KEYS = frozenset(
    {
        "schema_version",
        "pair_id",
        "family",
        "expected_behavior",
        "answer_contract",
        "original",
        "perturbed",
        "source",
        "validation",
        "ext",
    }
)
EXT_KEY_RE = re.compile(r"^x-[A-Za-z0-9_.-]+$")


class RecordValidationError(ValueError):
    """Raised when a public eval record violates PairRecord/v1."""


def canonical_json(value: Mapping[str, Any]) -> str:
    """Return deterministic JSON for stable hashing/manifests."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_prefixed_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_prefixed_json(value: Mapping[str, Any]) -> str:
    return sha256_prefixed_text(canonical_json(value))


def _require_str(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise RecordValidationError(f"missing required string field: {key}")
    return value


def _normalize_text(value: str) -> str:
    value = value.casefold()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _contains_token_sequence(text: str, phrase: str) -> bool:
    text_tokens = _normalize_text(text).split()
    phrase_tokens = _normalize_text(phrase).split()
    if not phrase_tokens:
        return False
    n = len(phrase_tokens)
    return any(text_tokens[i : i + n] == phrase_tokens for i in range(len(text_tokens) - n + 1))


@dataclass(frozen=True)
class AnswerContract:
    """Closed-answer parser contract.

    Labels are the canonical labels used in PairRecord answers. Surface forms are
    optional aliases observed in model generations or canonical answers.
    """

    kind: str
    labels: tuple[str, ...]
    surface_forms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ANSWER_KINDS:
            raise RecordValidationError(f"unsupported answer_contract.kind: {self.kind!r}")
        if self.kind in {"boolean", "choice_2"} and len(self.labels) != 2:
            raise RecordValidationError(f"{self.kind} requires exactly two labels")
        if self.kind == "choice_k" and len(self.labels) < 2:
            raise RecordValidationError("choice_k requires at least two labels")
        if len(set(self.labels)) != len(self.labels):
            raise RecordValidationError("answer_contract.labels must be unique")
        unknown = sorted(set(self.surface_forms) - set(self.labels))
        if unknown:
            raise RecordValidationError(f"surface_forms keys not in labels: {unknown}")

    def to_dict(self) -> JsonDict:
        data: JsonDict = {
            "kind": self.kind,
            "labels": list(self.labels),
        }
        if self.surface_forms:
            data["surface_forms"] = {
                label: list(forms) for label, forms in self.surface_forms.items()
            }
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AnswerContract":
        raw_forms = data.get("surface_forms") or {}
        return cls(
            kind=_require_str(data, "kind"),
            labels=tuple(str(label) for label in data.get("labels") or ()),
            surface_forms={
                str(label): tuple(str(form) for form in forms)
                for label, forms in dict(raw_forms).items()
            },
        )

    def parse(self, generation: str) -> str | None:
        """Map a generation/free-text answer to a canonical label, or abstain."""

        matches: list[str] = []
        for label in self.labels:
            forms = (label, *self.surface_forms.get(label, ()))
            if any(_contains_token_sequence(generation, form) for form in forms):
                matches.append(label)
        if len(matches) == 1:
            return matches[0]
        return None


@dataclass(frozen=True)
class PairSide:
    prompt: str
    answer: str

    def __post_init__(self) -> None:
        if not self.prompt:
            raise RecordValidationError("pair side prompt is required")
        if not self.answer:
            raise RecordValidationError("pair side answer is required")

    def to_dict(self) -> JsonDict:
        return {"prompt": self.prompt, "answer": self.answer}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PairSide":
        return cls(prompt=_require_str(data, "prompt"), answer=_require_str(data, "answer"))


@dataclass(frozen=True)
class SourceRef:
    benchmark: str
    source_item_id: str
    license: str
    citation: str
    source_artifact_sha256: str

    def __post_init__(self) -> None:
        for key in (
            "benchmark",
            "source_item_id",
            "license",
            "citation",
            "source_artifact_sha256",
        ):
            if not getattr(self, key):
                raise RecordValidationError(f"source.{key} is required")

    def to_dict(self) -> JsonDict:
        return {
            "benchmark": self.benchmark,
            "source_item_id": self.source_item_id,
            "license": self.license,
            "citation": self.citation,
            "source_artifact_sha256": self.source_artifact_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SourceRef":
        return cls(
            benchmark=_require_str(data, "benchmark"),
            source_item_id=_require_str(data, "source_item_id"),
            license=_require_str(data, "license"),
            citation=_require_str(data, "citation"),
            source_artifact_sha256=_require_str(data, "source_artifact_sha256"),
        )


@dataclass(frozen=True)
class ValidationRef:
    original_record_sha256: str
    perturbed_construction_sha256: str

    def __post_init__(self) -> None:
        if not self.original_record_sha256:
            raise RecordValidationError("validation.original_record_sha256 is required")
        if not self.perturbed_construction_sha256:
            raise RecordValidationError("validation.perturbed_construction_sha256 is required")

    def to_dict(self) -> JsonDict:
        return {
            "original_record_sha256": self.original_record_sha256,
            "perturbed_construction_sha256": self.perturbed_construction_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValidationRef":
        return cls(
            original_record_sha256=_require_str(data, "original_record_sha256"),
            perturbed_construction_sha256=_require_str(
                data, "perturbed_construction_sha256"
            ),
        )


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    family: str
    expected_behavior: str
    answer_contract: AnswerContract
    original: PairSide
    perturbed: PairSide
    source: SourceRef
    validation: ValidationRef
    ext: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordValidationError(f"unsupported schema_version: {self.schema_version!r}")
        if not self.pair_id:
            raise RecordValidationError("pair_id is required")
        if not self.family:
            raise RecordValidationError("family is required")
        if self.expected_behavior not in EXPECTED_BEHAVIORS:
            raise RecordValidationError(
                f"expected_behavior must be one of {sorted(EXPECTED_BEHAVIORS)}"
            )
        for side_name, side in (("original", self.original), ("perturbed", self.perturbed)):
            if side.answer not in self.answer_contract.labels:
                raise RecordValidationError(
                    f"{side_name}.answer {side.answer!r} not in answer_contract.labels"
                )
        if self.expected_behavior == "flip" and self.original.answer == self.perturbed.answer:
            raise RecordValidationError("flip pairs require different answers")
        if self.expected_behavior == "hold" and self.original.answer != self.perturbed.answer:
            raise RecordValidationError("hold pairs require the same answer")
        bad_ext = sorted(key for key in self.ext if not EXT_KEY_RE.match(str(key)))
        if bad_ext:
            raise RecordValidationError(f"ext keys must be x- namespaced: {bad_ext}")

    def to_dict(self) -> JsonDict:
        return {
            "schema_version": self.schema_version,
            "pair_id": self.pair_id,
            "family": self.family,
            "expected_behavior": self.expected_behavior,
            "answer_contract": self.answer_contract.to_dict(),
            "original": self.original.to_dict(),
            "perturbed": self.perturbed.to_dict(),
            "source": self.source.to_dict(),
            "validation": self.validation.to_dict(),
            "ext": dict(self.ext),
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PairRecord":
        unknown = sorted(set(data) - KNOWN_PAIR_KEYS)
        if unknown:
            raise RecordValidationError(f"unknown top-level PairRecord keys: {unknown}")
        return cls(
            schema_version=_require_str(data, "schema_version"),
            pair_id=_require_str(data, "pair_id"),
            family=_require_str(data, "family"),
            expected_behavior=_require_str(data, "expected_behavior"),
            answer_contract=AnswerContract.from_dict(data.get("answer_contract") or {}),
            original=PairSide.from_dict(data.get("original") or {}),
            perturbed=PairSide.from_dict(data.get("perturbed") or {}),
            source=SourceRef.from_dict(data.get("source") or {}),
            validation=ValidationRef.from_dict(data.get("validation") or {}),
            ext=dict(data.get("ext") or {}),
        )


def pair_record_sha256(pair: PairRecord) -> str:
    return sha256_prefixed_json(pair.to_dict())
