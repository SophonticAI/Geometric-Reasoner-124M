"""Eval-only scoring for PairRecord/v1 predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .records import PairRecord


@dataclass(frozen=True)
class PairPrediction:
    original: str
    perturbed: str


@dataclass(frozen=True)
class PairMetrics:
    total: int
    flip_pairs: int
    hold_pairs: int
    strict_flips: int
    hold_successes: int
    spurious_changes: int
    spurious_flips: int
    original_correct: int
    perturbed_correct: int
    abstentions: int

    @property
    def strict_flip_rate(self) -> float:
        return self.strict_flips / self.flip_pairs if self.flip_pairs else 0.0

    @property
    def hold_success_rate(self) -> float:
        return self.hold_successes / self.hold_pairs if self.hold_pairs else 0.0

    @property
    def spurious_change_rate(self) -> float:
        return self.spurious_changes / self.hold_pairs if self.hold_pairs else 0.0

    @property
    def spurious_flip_rate(self) -> float:
        return self.spurious_flips / self.hold_pairs if self.hold_pairs else 0.0

    @property
    def original_accuracy(self) -> float:
        return self.original_correct / self.total if self.total else 0.0

    @property
    def perturbed_accuracy(self) -> float:
        return self.perturbed_correct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "total": self.total,
            "flip_pairs": self.flip_pairs,
            "hold_pairs": self.hold_pairs,
            "strict_flips": self.strict_flips,
            "strict_flip_rate": self.strict_flip_rate,
            "hold_successes": self.hold_successes,
            "hold_success_rate": self.hold_success_rate,
            "spurious_changes": self.spurious_changes,
            "spurious_change_rate": self.spurious_change_rate,
            "spurious_flips": self.spurious_flips,
            "spurious_flip_rate": self.spurious_flip_rate,
            "original_correct": self.original_correct,
            "original_accuracy": self.original_accuracy,
            "perturbed_correct": self.perturbed_correct,
            "perturbed_accuracy": self.perturbed_accuracy,
            "abstentions": self.abstentions,
        }


def score_predictions(
    pairs: Sequence[PairRecord],
    predictions: Mapping[str, PairPrediction | Mapping[str, str]],
) -> PairMetrics:
    """Score parsed or raw model predictions against PairRecord/v1 pairs."""

    flip_pairs = hold_pairs = 0
    strict_flips = hold_successes = 0
    spurious_changes = spurious_flips = 0
    original_correct = perturbed_correct = 0
    abstentions = 0

    for pair in pairs:
        raw = predictions[pair.pair_id]
        pred = (
            raw
            if isinstance(raw, PairPrediction)
            else PairPrediction(original=str(raw["original"]), perturbed=str(raw["perturbed"]))
        )
        original_label = pair.answer_contract.parse(pred.original)
        perturbed_label = pair.answer_contract.parse(pred.perturbed)
        if original_label is None:
            abstentions += 1
        if perturbed_label is None:
            abstentions += 1

        original_ok = original_label == pair.original.answer
        perturbed_ok = perturbed_label == pair.perturbed.answer
        original_correct += int(original_ok)
        perturbed_correct += int(perturbed_ok)

        if pair.expected_behavior == "flip":
            flip_pairs += 1
            strict_flips += int(original_ok and perturbed_ok)
        else:
            hold_pairs += 1
            hold_successes += int(original_ok and perturbed_ok)
            changed = (
                original_label is not None
                and perturbed_label is not None
                and original_label != perturbed_label
            )
            spurious_changes += int(changed)
            spurious_flips += int(original_ok and perturbed_label is not None and not perturbed_ok)

    return PairMetrics(
        total=len(pairs),
        flip_pairs=flip_pairs,
        hold_pairs=hold_pairs,
        strict_flips=strict_flips,
        hold_successes=hold_successes,
        spurious_changes=spurious_changes,
        spurious_flips=spurious_flips,
        original_correct=original_correct,
        perturbed_correct=perturbed_correct,
        abstentions=abstentions,
    )
