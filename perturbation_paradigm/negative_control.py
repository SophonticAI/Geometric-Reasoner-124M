"""Checkpoint-free negative controls for PairRecord/v1 artifacts."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .io import load_pairs
from .records import PairRecord
from .scoring import PairMetrics, PairPrediction, score_predictions


REPORT_SCHEMA_VERSION = "perturbation-paradigm/NegativeControlReport/v1"


@dataclass(frozen=True)
class NegativeControlReport:
    backend: str
    pairs_path: str | list[str]
    metrics: PairMetrics
    family_metrics: Mapping[str, PairMetrics]
    predictions: Mapping[str, PairPrediction]
    model: str | None = None
    seed: int | None = None
    include_predictions: bool = False
    sample_strategy: str | None = None
    sample_seed: int | None = None
    source_pair_count: int | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "backend": self.backend,
            "model": self.model,
            "seed": self.seed,
            "pairs_path": self.pairs_path,
            "pair_count": self.metrics.total,
            "metrics": self.metrics.to_dict(),
            "family_metrics": {
                family: metrics.to_dict()
                for family, metrics in sorted(self.family_metrics.items())
            },
            "prediction_count": len(self.predictions),
            "predictions_included": self.include_predictions,
        }
        if self.sample_strategy is not None:
            data["sample_strategy"] = self.sample_strategy
        if self.sample_seed is not None:
            data["sample_seed"] = self.sample_seed
        if self.source_pair_count is not None:
            data["source_pair_count"] = self.source_pair_count
        if self.include_predictions:
            data["predictions"] = [
                {
                    "pair_id": pair_id,
                    "original": prediction.original,
                    "perturbed": prediction.perturbed,
                }
                for pair_id, prediction in sorted(self.predictions.items())
            ]
        return data


def random_choice_predictions(
    pairs: Sequence[PairRecord],
    *,
    seed: int = 0,
) -> dict[str, PairPrediction]:
    """Uniform random labels for each side; useful as a pure chance sanity check."""

    rng = random.Random(seed)
    predictions: dict[str, PairPrediction] = {}
    for pair in pairs:
        labels = tuple(pair.answer_contract.labels)
        predictions[pair.pair_id] = PairPrediction(
            original=rng.choice(labels),
            perturbed=rng.choice(labels),
        )
    return predictions


def mlx_lm_choice_predictions(
    pairs: Sequence[PairRecord],
    *,
    model_id: str = "gpt2",
) -> dict[str, PairPrediction]:
    """Score each closed-answer label as a continuation using an MLX-LM model."""

    try:
        import mlx.core as mx
        from mlx_lm import load
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise RuntimeError(
            "mlx-lm negative control requires the mlx optional dependencies"
        ) from exc

    model, tokenizer = load(model_id)
    if hasattr(model, "eval"):
        model.eval()

    predictions: dict[str, PairPrediction] = {}
    for pair in pairs:
        predictions[pair.pair_id] = PairPrediction(
            original=_best_label_mlx(
                model,
                tokenizer,
                pair.original.prompt,
                pair.answer_contract.labels,
                mx=mx,
            ),
            perturbed=_best_label_mlx(
                model,
                tokenizer,
                pair.perturbed.prompt,
                pair.answer_contract.labels,
                mx=mx,
            ),
        )
    return predictions


def build_report(
    pairs: Sequence[PairRecord],
    *,
    pairs_path: str | list[str],
    backend: str,
    seed: int = 0,
    model: str | None = None,
    include_predictions: bool = False,
    sample_strategy: str | None = None,
    sample_seed: int | None = None,
    source_pair_count: int | None = None,
) -> NegativeControlReport:
    if backend == "random":
        predictions = random_choice_predictions(pairs, seed=seed)
    elif backend == "mlx-lm-choice":
        predictions = mlx_lm_choice_predictions(pairs, model_id=model or "gpt2")
    else:
        raise ValueError(f"unknown negative-control backend: {backend}")
    return NegativeControlReport(
        backend=backend,
        model=model,
        seed=seed if backend == "random" else None,
        pairs_path=pairs_path,
        metrics=score_predictions(pairs, predictions),
        family_metrics=_family_metrics(pairs, predictions),
        predictions=predictions,
        include_predictions=include_predictions,
        sample_strategy=sample_strategy,
        sample_seed=sample_seed,
        source_pair_count=source_pair_count,
    )


def write_report(path: str | Path, report: NegativeControlReport) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")


def _best_label_mlx(model, tokenizer, prompt: str, labels: Sequence[str], *, mx) -> str:
    encoded = {label: _encode(tokenizer, " " + label) for label in labels}
    if all(len(token_ids) == 1 for token_ids in encoded.values()):
        logprobs = _next_token_logprobs_mlx(model, tokenizer, prompt, mx=mx)
        scores = {label: float(logprobs[token_ids[0]].item()) for label, token_ids in encoded.items()}
        return max(scores.items(), key=lambda item: item[1])[0]

    scores = {
        label: _continuation_logprob_mlx(model, tokenizer, prompt, " " + label, mx=mx)
        for label in labels
    }
    return max(scores.items(), key=lambda item: item[1])[0]


def _next_token_logprobs_mlx(model, tokenizer, prompt: str, *, mx):
    prompt_ids = _encode(tokenizer, prompt)
    if not prompt_ids:
        return mx.array([])
    logits = model(mx.array(prompt_ids)[None])
    row = logits[0, -1, :]
    return row - mx.logsumexp(row, keepdims=False)


def _continuation_logprob_mlx(model, tokenizer, prompt: str, continuation: str, *, mx) -> float:
    prompt_ids = _encode(tokenizer, prompt)
    continuation_ids = _encode(tokenizer, continuation)
    if not prompt_ids or not continuation_ids:
        return float("-inf")

    full_ids = prompt_ids + continuation_ids
    logits = model(mx.array(full_ids[:-1])[None])
    token_logprobs: list[float] = []
    for offset, token_id in enumerate(continuation_ids):
        position = len(prompt_ids) - 1 + offset
        row = logits[0, position, :]
        logprobs = row - mx.logsumexp(row, keepdims=False)
        token_logprobs.append(float(logprobs[token_id].item()))
    return sum(token_logprobs) / len(token_logprobs)


def _encode(tokenizer, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _family_metrics(
    pairs: Sequence[PairRecord],
    predictions: Mapping[str, PairPrediction],
) -> dict[str, PairMetrics]:
    by_family: dict[str, list[PairRecord]] = {}
    for pair in pairs:
        by_family.setdefault(pair.family, []).append(pair)
    return {
        family: score_predictions(
            family_pairs,
            {pair.pair_id: predictions[pair.pair_id] for pair in family_pairs},
        )
        for family, family_pairs in sorted(by_family.items())
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="PairRecord/v1 JSONL input")
    parser.add_argument("--output", required=True, help="Negative-control JSON report")
    parser.add_argument(
        "--backend",
        choices=("random", "mlx-lm-choice"),
        default="random",
        help="Control backend to run",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random backend seed")
    parser.add_argument("--model", default="gpt2", help="MLX-LM model id")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional smoke subset")
    parser.add_argument(
        "--include-predictions",
        action="store_true",
        help="Include per-pair predictions in the JSON report",
    )
    args = parser.parse_args()

    pairs = load_pairs(args.pairs)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]
    report = build_report(
        pairs,
        pairs_path=args.pairs,
        backend=args.backend,
        seed=args.seed,
        model=args.model if args.backend == "mlx-lm-choice" else None,
        include_predictions=args.include_predictions,
    )
    write_report(args.output, report)
    print(json.dumps(report.to_dict()["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
