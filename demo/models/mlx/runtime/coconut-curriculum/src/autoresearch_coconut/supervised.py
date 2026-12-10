"""Stage-aware Coconut supervised feature construction.

The helpers here mirror the official Coconut supervision layout closely enough
for a small trainer:

- question tokens
- optional start/end latent markers
- repeated latent placeholders for the scheduled stage
- remaining textual reasoning steps
- answer tokens with EOS

The module also includes a small batch collator that left-pads examples to
align their earliest latent token, matching the general shape of the official
collator's cache-friendly batching behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from .data import CoconutExample
from .tokenizer import CoconutTokenizer


LABEL_PAD_TOKEN_ID = -100


def _effective_retain_text_steps(
    total_steps: int,
    *,
    retain_text_steps: int,
    retain_text_steps_min_total_steps: int,
) -> int:
    if retain_text_steps <= 0:
        return 0
    if retain_text_steps_min_total_steps > 0 and total_steps < retain_text_steps_min_total_steps:
        return 0
    return retain_text_steps


def _scheduled_latent_steps(
    total_steps: int,
    *,
    max_latent_stage: int,
    pad_latent_to_max: bool,
    stage_index: int,
    latent_replacement_ratio: float | None,
    latent_step_count: int | None,
    no_cot: bool,
) -> tuple[int, int]:
    capped_latent_steps = (
        max_latent_stage if pad_latent_to_max else min(total_steps, max_latent_stage)
    )
    if no_cot:
        return 0, total_steps
    if latent_step_count is not None:
        latent_steps = min(max(latent_step_count, 0), capped_latent_steps)
        skipped_steps = min(latent_steps, total_steps)
        return latent_steps, skipped_steps
    if latent_replacement_ratio is not None:
        if latent_replacement_ratio <= 0.0:
            latent_steps = 0
        elif latent_replacement_ratio >= 1.0:
            latent_steps = capped_latent_steps
        else:
            latent_steps = max(1, int(capped_latent_steps * latent_replacement_ratio))
        skipped_steps = min(latent_steps, total_steps)
        return latent_steps, skipped_steps
    if stage_index > max_latent_stage:
        return capped_latent_steps, total_steps
    latent_steps = min(stage_index, total_steps)
    skipped_steps = min(stage_index, total_steps)
    return latent_steps, skipped_steps


@dataclass(frozen=True, slots=True)
class CoconutFeature:
    example_id: str
    split: str
    task: str
    answer_type: str
    generation_hops: int | None
    pair_group_id: str | None
    perturbation_type: str | None
    perturbation_role: str | None
    diagnostic_category: str | None
    answer_should_change: bool | None
    stage_index: int
    stage_name: str | None
    max_latent_stage: int
    pad_latent_to_max: bool
    c_thought: int
    skipped_steps: int
    latent_steps: int
    latent_step_offset: int
    latent_start_step: int
    total_step_count: int
    retained_text_steps: int
    latent_token_count: int
    question_token_count: int
    step_token_count: int
    retained_step_token_count: int
    answer_token_count: int
    first_latent_position: int | None
    latent_positions: tuple[int, ...]
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    attention_mask: tuple[int, ...]
    position_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CoconutPrompt:
    example_id: str
    split: str
    task: str
    stage_index: int
    stage_name: str | None
    max_latent_stage: int
    pad_latent_to_max: bool
    c_thought: int
    latent_steps: int
    latent_step_offset: int
    latent_start_step: int
    retained_text_steps: int
    latent_token_count: int
    question_token_count: int
    retained_step_token_count: int
    first_latent_position: int | None
    latent_positions: tuple[int, ...]
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    position_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CoconutBatch:
    input_ids: np.ndarray
    labels: np.ndarray
    attention_mask: np.ndarray
    position_ids: np.ndarray
    example_ids: tuple[str, ...]
    stage_indices: tuple[int, ...]
    first_latent_positions: tuple[int | None, ...]
    aligned_first_latent_positions: tuple[int | None, ...]
    left_padding: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "input_ids": self.input_ids,
            "labels": self.labels,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "example_ids": self.example_ids,
            "stage_indices": self.stage_indices,
            "first_latent_positions": self.first_latent_positions,
            "aligned_first_latent_positions": self.aligned_first_latent_positions,
            "left_padding": self.left_padding,
        }


def build_coconut_feature(
    example: CoconutExample,
    tokenizer: CoconutTokenizer,
    *,
    stage_index: int,
    latent_step_count: int | None = None,
    latent_replacement_ratio: float | None = None,
    include_special_markers: bool = True,
    c_thought: int | None = None,
    no_cot: bool = False,
    retain_text_steps: int = 0,
    retain_text_steps_min_total_steps: int = 0,
    latent_step_offset: int = 0,
) -> CoconutFeature:
    """Build one Coconut-style supervised feature."""

    if stage_index < 0:
        raise ValueError("stage_index must be >= 0")

    max_latent_stage = example.curriculum.max_latent_stage
    pad_latent_to_max = example.curriculum.pad_latent_to_max
    effective_c_thought = (
        example.curriculum.recommended_c_thought if c_thought is None else c_thought
    )
    if effective_c_thought < 1:
        raise ValueError("c_thought must be >= 1")
    if retain_text_steps < 0:
        raise ValueError("retain_text_steps must be >= 0")
    if retain_text_steps_min_total_steps < 0:
        raise ValueError("retain_text_steps_min_total_steps must be >= 0")
    if latent_step_offset < 0:
        raise ValueError("latent_step_offset must be >= 0")

    question_tokens = tokenizer.encode_question(example.question)
    step_tokens = [tokenizer.encode_step(step) for step in example.steps]
    answer_tokens = tokenizer.encode_answer(example.answer)
    benchmark_metadata = example.benchmark_metadata or {}
    perturbation = example.perturbation or {}
    effective_retain_text_steps = _effective_retain_text_steps(
        len(step_tokens),
        retain_text_steps=retain_text_steps,
        retain_text_steps_min_total_steps=retain_text_steps_min_total_steps,
    )

    latent_steps, skipped_steps = _scheduled_latent_steps(
        len(step_tokens),
        max_latent_stage=max_latent_stage,
        pad_latent_to_max=pad_latent_to_max,
        stage_index=stage_index,
        latent_replacement_ratio=latent_replacement_ratio,
        latent_step_count=latent_step_count,
        no_cot=no_cot,
    )

    if not no_cot and effective_retain_text_steps > 0:
        max_replaceable_steps = max(0, len(step_tokens) - effective_retain_text_steps)
        latent_steps = min(latent_steps, max_replaceable_steps)
        skipped_steps = min(latent_steps, len(step_tokens))

    latent_token_count = latent_steps * effective_c_thought
    if latent_steps <= 0:
        latent_start_step = 0
    else:
        max_latent_start = max(0, len(step_tokens) - effective_retain_text_steps - latent_steps)
        latent_start_step = min(latent_step_offset, max_latent_start)
    latent_end_step = min(len(step_tokens), latent_start_step + latent_steps)

    marker_tokens = 2 if include_special_markers else 0
    start_marker = [tokenizer.start_latent_token_id] if include_special_markers else []
    end_marker = [tokenizer.end_latent_token_id] if include_special_markers else []
    latent_tokens = [tokenizer.latent_token_id] * latent_token_count
    retained_prefix_step_tokens = [
        token for step in step_tokens[:latent_start_step] for token in step
    ]
    retained_suffix_step_tokens = [
        token for step in step_tokens[latent_end_step:] for token in step
    ]
    remaining_step_tokens = retained_prefix_step_tokens + retained_suffix_step_tokens
    retained_text_steps_effective = max(0, len(step_tokens) - skipped_steps)

    input_ids = (
        question_tokens
        + retained_prefix_step_tokens
        + start_marker
        + latent_tokens
        + end_marker
        + retained_suffix_step_tokens
        + answer_tokens
    )
    supervision_mask = (
        [False] * len(question_tokens)
        + [True] * len(retained_prefix_step_tokens)
        + [False] * (marker_tokens + latent_token_count)
        + [True] * (len(retained_suffix_step_tokens) + len(answer_tokens))
    )
    labels = [
        token_id if should_supervise else LABEL_PAD_TOKEN_ID
        for token_id, should_supervise in zip(input_ids, supervision_mask, strict=True)
    ]
    attention_mask = [1] * len(input_ids)
    position_ids = list(range(len(input_ids)))

    first_latent_position = (
        len(question_tokens)
        + len(retained_prefix_step_tokens)
        + (1 if include_special_markers else 0)
        if latent_token_count > 0
        else None
    )
    latent_positions = (
        tuple(range(first_latent_position, first_latent_position + latent_token_count))
        if first_latent_position is not None
        else ()
    )

    return CoconutFeature(
        example_id=example.example_id,
        split=example.split,
        task=example.task,
        answer_type="numeric"
        if any(character.isdigit() for character in example.answer)
        else "text",
        generation_hops=_optional_int(benchmark_metadata.get("generation_hops")),
        pair_group_id=_optional_string(perturbation.get("pair_id")),
        perturbation_type=_optional_string(
            perturbation.get("perturbation_type") or perturbation.get("pair_type")
        ),
        perturbation_role=_optional_string(
            perturbation.get("pair_role") or perturbation.get("role")
        ),
        diagnostic_category=_optional_string(perturbation.get("diagnostic_category")),
        answer_should_change=_optional_bool(
            perturbation.get("answer_should_change")
            if "answer_should_change" in perturbation
            else perturbation.get("answer_should_flip")
        ),
        stage_index=stage_index,
        stage_name=example.curriculum.stage_hint,
        max_latent_stage=max_latent_stage,
        pad_latent_to_max=pad_latent_to_max,
        c_thought=effective_c_thought,
        skipped_steps=skipped_steps,
        latent_steps=latent_steps,
        latent_step_offset=latent_step_offset,
        latent_start_step=latent_start_step,
        total_step_count=len(step_tokens),
        retained_text_steps=retained_text_steps_effective,
        latent_token_count=latent_token_count,
        question_token_count=len(question_tokens),
        step_token_count=sum(len(step) for step in step_tokens),
        retained_step_token_count=len(remaining_step_tokens),
        answer_token_count=len(answer_tokens),
        first_latent_position=first_latent_position,
        latent_positions=latent_positions,
        input_ids=tuple(input_ids),
        labels=tuple(labels),
        attention_mask=tuple(attention_mask),
        position_ids=tuple(position_ids),
    )


def build_coconut_features(
    examples: Sequence[CoconutExample],
    tokenizer: CoconutTokenizer,
    *,
    stage_index: int,
    latent_step_count: int | None = None,
    latent_replacement_ratio: float | None = None,
    include_special_markers: bool = True,
    c_thought: int | None = None,
    no_cot: bool = False,
    retain_text_steps: int = 0,
    retain_text_steps_min_total_steps: int = 0,
    latent_step_offset: int = 0,
) -> list[CoconutFeature]:
    return [
        build_coconut_feature(
            example,
            tokenizer,
            stage_index=stage_index,
            latent_step_count=latent_step_count,
            latent_replacement_ratio=latent_replacement_ratio,
            include_special_markers=include_special_markers,
            c_thought=c_thought,
            no_cot=no_cot,
            retain_text_steps=retain_text_steps,
            retain_text_steps_min_total_steps=retain_text_steps_min_total_steps,
            latent_step_offset=latent_step_offset,
        )
        for example in examples
    ]


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _optional_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def build_question_latent_prompt(
    example: CoconutExample,
    tokenizer: CoconutTokenizer,
    *,
    stage_index: int,
    latent_step_count: int | None = None,
    latent_replacement_ratio: float | None = None,
    include_special_markers: bool = True,
    c_thought: int | None = None,
    no_cot: bool = False,
    retain_text_steps: int = 0,
    retain_text_steps_min_total_steps: int = 0,
    latent_step_offset: int = 0,
) -> CoconutPrompt:
    """Build a question-plus-latent prompt for generation evaluation."""

    if stage_index < 0:
        raise ValueError("stage_index must be >= 0")

    max_latent_stage = example.curriculum.max_latent_stage
    pad_latent_to_max = example.curriculum.pad_latent_to_max
    effective_c_thought = (
        example.curriculum.recommended_c_thought if c_thought is None else c_thought
    )
    if effective_c_thought < 1:
        raise ValueError("c_thought must be >= 1")
    if retain_text_steps < 0:
        raise ValueError("retain_text_steps must be >= 0")
    if retain_text_steps_min_total_steps < 0:
        raise ValueError("retain_text_steps_min_total_steps must be >= 0")
    if latent_step_offset < 0:
        raise ValueError("latent_step_offset must be >= 0")

    question_tokens = tokenizer.encode_question(example.question)
    effective_retain_text_steps = _effective_retain_text_steps(
        len(example.steps),
        retain_text_steps=retain_text_steps,
        retain_text_steps_min_total_steps=retain_text_steps_min_total_steps,
    )
    latent_steps, _ = _scheduled_latent_steps(
        len(example.steps),
        max_latent_stage=max_latent_stage,
        pad_latent_to_max=pad_latent_to_max,
        stage_index=stage_index,
        latent_replacement_ratio=latent_replacement_ratio,
        latent_step_count=latent_step_count,
        no_cot=no_cot,
    )

    if not no_cot and effective_retain_text_steps > 0:
        max_replaceable_steps = max(0, len(example.steps) - effective_retain_text_steps)
        latent_steps = min(latent_steps, max_replaceable_steps)

    latent_token_count = latent_steps * effective_c_thought
    if latent_steps <= 0:
        latent_start_step = 0
    else:
        max_latent_start = max(0, len(example.steps) - effective_retain_text_steps - latent_steps)
        latent_start_step = min(latent_step_offset, max_latent_start)
    latent_end_step = min(len(example.steps), latent_start_step + latent_steps)
    start_marker = [tokenizer.start_latent_token_id] if include_special_markers else []
    end_marker = [tokenizer.end_latent_token_id] if include_special_markers else []
    latent_tokens = [tokenizer.latent_token_id] * latent_token_count
    retained_prefix_step_tokens = [
        token
        for step in example.steps[:latent_start_step]
        for token in tokenizer.encode_step(step)
    ]
    retained_suffix_step_tokens = [
        token
        for step in example.steps[latent_end_step:]
        for token in tokenizer.encode_step(step)
    ]
    remaining_step_tokens = retained_prefix_step_tokens + retained_suffix_step_tokens
    retained_text_steps_effective = max(0, len(example.steps) - latent_steps)

    input_ids = (
        question_tokens
        + retained_prefix_step_tokens
        + start_marker
        + latent_tokens
        + end_marker
        + retained_suffix_step_tokens
    )
    attention_mask = [1] * len(input_ids)
    position_ids = list(range(len(input_ids)))

    first_latent_position = (
        len(question_tokens)
        + len(retained_prefix_step_tokens)
        + (1 if include_special_markers else 0)
        if latent_token_count > 0
        else None
    )
    latent_positions = (
        tuple(range(first_latent_position, first_latent_position + latent_token_count))
        if first_latent_position is not None
        else ()
    )

    return CoconutPrompt(
        example_id=example.example_id,
        split=example.split,
        task=example.task,
        stage_index=stage_index,
        stage_name=example.curriculum.stage_hint,
        max_latent_stage=max_latent_stage,
        pad_latent_to_max=pad_latent_to_max,
        c_thought=effective_c_thought,
        latent_steps=latent_steps,
        latent_step_offset=latent_step_offset,
        latent_start_step=latent_start_step,
        retained_text_steps=retained_text_steps_effective,
        latent_token_count=latent_token_count,
        question_token_count=len(question_tokens),
        retained_step_token_count=len(remaining_step_tokens),
        first_latent_position=first_latent_position,
        latent_positions=latent_positions,
        input_ids=tuple(input_ids),
        attention_mask=tuple(attention_mask),
        position_ids=tuple(position_ids),
    )


def collate_coconut_features(
    features: Sequence[CoconutFeature],
    *,
    pad_token_id: int,
    label_pad_token_id: int = LABEL_PAD_TOKEN_ID,
) -> CoconutBatch:
    """Left-pad and right-pad Coconut features into a uniform batch."""

    if not features:
        raise ValueError("features must be non-empty")

    latent_positions = [
        feature.first_latent_position
        for feature in features
        if feature.first_latent_position is not None
    ]
    alignment_target = max(latent_positions) if latent_positions else 0

    padded_input_ids: list[list[int]] = []
    padded_labels: list[list[int]] = []
    padded_attention_mask: list[list[int]] = []
    padded_position_ids: list[list[int]] = []
    left_padding: list[int] = []
    aligned_first_latent_positions: list[int | None] = []

    for feature in features:
        if feature.first_latent_position is None:
            left_pad = 0
            aligned_first_latent = None
        else:
            left_pad = max(alignment_target - feature.first_latent_position, 0)
            aligned_first_latent = feature.first_latent_position + left_pad
        left_padding.append(left_pad)
        aligned_first_latent_positions.append(aligned_first_latent)

        input_ids = [pad_token_id] * left_pad + list(feature.input_ids)
        labels = [label_pad_token_id] * left_pad + list(feature.labels)
        attention_mask = [0] * left_pad + list(feature.attention_mask)
        position_ids = [0] * left_pad + list(feature.position_ids)

        padded_input_ids.append(input_ids)
        padded_labels.append(labels)
        padded_attention_mask.append(attention_mask)
        padded_position_ids.append(position_ids)

    max_length = max(len(row) for row in padded_input_ids)

    for rows, pad_value in (
        (padded_input_ids, pad_token_id),
        (padded_labels, label_pad_token_id),
        (padded_attention_mask, 0),
        (padded_position_ids, 0),
    ):
        for row in rows:
            row.extend([pad_value] * (max_length - len(row)))

    return CoconutBatch(
        input_ids=np.asarray(padded_input_ids, dtype=np.int64),
        labels=np.asarray(padded_labels, dtype=np.int64),
        attention_mask=np.asarray(padded_attention_mask, dtype=np.int64),
        position_ids=np.asarray(padded_position_ids, dtype=np.int64),
        example_ids=tuple(feature.example_id for feature in features),
        stage_indices=tuple(feature.stage_index for feature in features),
        first_latent_positions=tuple(
            feature.first_latent_position for feature in features
        ),
        aligned_first_latent_positions=tuple(aligned_first_latent_positions),
        left_padding=tuple(left_padding),
    )
