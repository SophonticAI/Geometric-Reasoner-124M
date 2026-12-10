"""Curriculum-stage structures for the Coconut training track.

This module is intentionally small and stdlib-only. It defines typed stage
objects, schedule validation, and manifest-ready summary helpers without
assuming any trainer or model implementation details.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose
from typing import Literal

FeedbackMode = Literal["direct", "projected", "projected_norm_match"]
SupportMixPolicy = Literal[
    "manual",
    "stage0_answer_handoff_v1",
    "stage1_answer_handoff_v1",
]


@dataclass(frozen=True, slots=True)
class SupportMixPolicyPreset:
    uniform_prob_override: float
    uniform_mix_min_total_steps: int = 0
    uniform_mix_max_total_steps: int = 0
    uniform_mix_source_stage_indices: tuple[int, ...] = field(default_factory=tuple)


SUPPORT_MIX_POLICY_PRESETS: dict[str, SupportMixPolicyPreset] = {
    "stage0_answer_handoff_v1": SupportMixPolicyPreset(
        uniform_prob_override=0.05,
        uniform_mix_source_stage_indices=(0,),
    ),
    "stage1_answer_handoff_v1": SupportMixPolicyPreset(
        uniform_prob_override=0.05,
        uniform_mix_source_stage_indices=(1,),
    ),
}


def _validate_name(name: str, *, field_name: str) -> None:
    if not name or not name.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_step(value: int, *, field_name: str) -> None:
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0")


def _dedupe_sorted(values: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(values)))


def _normalize_support_mix_policy(value: str) -> str:
    normalized = value.strip() if value else "manual"
    return normalized or "manual"


def _apply_support_mix_policy(stage: "StageConfig") -> None:
    if stage.support_mix_policy == "manual":
        return

    try:
        preset = SUPPORT_MIX_POLICY_PRESETS[stage.support_mix_policy]
    except KeyError as exc:
        allowed = ", ".join(["manual", *sorted(SUPPORT_MIX_POLICY_PRESETS)])
        raise ValueError(
            f"stage.support_mix_policy must be one of: {allowed}"
        ) from exc

    if stage.uniform_prob_override is not None and not isclose(
        stage.uniform_prob_override,
        preset.uniform_prob_override,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "stage.uniform_prob_override must be omitted or match the preset value "
            f"when stage.support_mix_policy={stage.support_mix_policy!r}"
        )

    if stage.uniform_mix_min_total_steps not in (0, preset.uniform_mix_min_total_steps):
        raise ValueError(
            "stage.uniform_mix_min_total_steps must be omitted or match the preset value "
            f"when stage.support_mix_policy={stage.support_mix_policy!r}"
        )

    if stage.uniform_mix_max_total_steps not in (0, preset.uniform_mix_max_total_steps):
        raise ValueError(
            "stage.uniform_mix_max_total_steps must be omitted or match the preset value "
            f"when stage.support_mix_policy={stage.support_mix_policy!r}"
        )

    if (
        stage.uniform_mix_source_stage_indices
        and stage.uniform_mix_source_stage_indices != preset.uniform_mix_source_stage_indices
    ):
        raise ValueError(
            "stage.uniform_mix_source_stage_indices must be omitted or match the preset value "
            f"when stage.support_mix_policy={stage.support_mix_policy!r}"
        )

    object.__setattr__(stage, "uniform_prob_override", preset.uniform_prob_override)
    object.__setattr__(stage, "uniform_mix_min_total_steps", preset.uniform_mix_min_total_steps)
    object.__setattr__(stage, "uniform_mix_max_total_steps", preset.uniform_mix_max_total_steps)
    object.__setattr__(
        stage,
        "uniform_mix_source_stage_indices",
        preset.uniform_mix_source_stage_indices,
    )


@dataclass(frozen=True, slots=True)
class StageConfig:
    """One curriculum stage.

    Step windows are zero-based and use an exclusive end bound:
    ``start_step <= step < end_step``.

    If ``end_step`` is ``None``, the stage is open-ended and must be the final
    stage in a schedule.
    """

    name: str
    start_step: int
    end_step: int | None
    replace_layer_ids: tuple[int, ...] = field(default_factory=tuple)
    latent_step_count: int | None = None
    latent_replacement_ratio: float = 0.0
    latent_step_offset: int = 0
    compression_factor: int = 1
    feedback_mode: FeedbackMode = "direct"
    loss_mask_is_active: bool = False
    support_mix_policy: SupportMixPolicy = "manual"
    uniform_prob_override: float | None = None
    uniform_mix_min_total_steps: int = 0
    uniform_mix_max_total_steps: int = 0
    uniform_mix_source_stage_indices: tuple[int, ...] = field(default_factory=tuple)
    retain_text_steps: int = 0
    retain_text_steps_min_total_steps: int = 0
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "replace_layer_ids", _dedupe_sorted(self.replace_layer_ids))
        object.__setattr__(
            self,
            "uniform_mix_source_stage_indices",
            _dedupe_sorted(self.uniform_mix_source_stage_indices),
        )
        object.__setattr__(
            self,
            "support_mix_policy",
            _normalize_support_mix_policy(self.support_mix_policy),
        )
        _apply_support_mix_policy(self)
        validate_stage_config(self)

    @property
    def replace_layer_count(self) -> int:
        return len(self.replace_layer_ids)

    @property
    def is_open_ended(self) -> bool:
        return self.end_step is None

    def contains_step(self, step: int) -> bool:
        _validate_step(step, field_name="step")
        if step < self.start_step:
            return False
        if self.end_step is None:
            return True
        return step < self.end_step

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "replace_layer_ids": list(self.replace_layer_ids),
            "replace_layer_count": self.replace_layer_count,
            "latent_step_count": self.latent_step_count,
            "latent_replacement_ratio": self.latent_replacement_ratio,
            "latent_step_offset": self.latent_step_offset,
            "compression_factor": self.compression_factor,
            "feedback_mode": self.feedback_mode,
            "loss_mask_is_active": self.loss_mask_is_active,
            "support_mix_policy": self.support_mix_policy,
            "uniform_prob_override": self.uniform_prob_override,
            "uniform_mix_min_total_steps": self.uniform_mix_min_total_steps,
            "uniform_mix_max_total_steps": self.uniform_mix_max_total_steps,
            "uniform_mix_source_stage_indices": list(self.uniform_mix_source_stage_indices),
            "retain_text_steps": self.retain_text_steps,
            "retain_text_steps_min_total_steps": self.retain_text_steps_min_total_steps,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class StageSchedule:
    """An ordered curriculum schedule made of validated stages."""

    name: str
    stages: tuple[StageConfig, ...]
    total_steps: int | None = None
    version: int = 1

    def __post_init__(self) -> None:
        validate_stage_schedule(self)

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    def stage_for_step(self, step: int) -> StageConfig:
        _validate_step(step, field_name="step")
        for stage in self.stages:
            if stage.contains_step(step):
                return stage
        raise ValueError(f"no curriculum stage covers step {step}")

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "total_steps": self.total_steps,
            "stage_count": self.stage_count,
            "stage_names": [stage.name for stage in self.stages],
            "stages": [stage.to_summary_dict() for stage in self.stages],
        }


def validate_stage_config(stage: StageConfig) -> None:
    _validate_name(stage.name, field_name="stage.name")
    _validate_step(stage.start_step, field_name="stage.start_step")

    if stage.end_step is not None:
        _validate_step(stage.end_step, field_name="stage.end_step")
        if stage.end_step <= stage.start_step:
            raise ValueError("stage.end_step must be greater than stage.start_step")

    if not 0.0 <= stage.latent_replacement_ratio <= 1.0:
        raise ValueError("stage.latent_replacement_ratio must be between 0.0 and 1.0")
    if stage.latent_step_count is not None and stage.latent_step_count < 0:
        raise ValueError("stage.latent_step_count must be >= 0 when provided")
    if stage.latent_step_count is not None and stage.latent_replacement_ratio > 0.0:
        raise ValueError(
            "stage.latent_step_count and stage.latent_replacement_ratio cannot both be active"
        )
    if stage.latent_step_offset < 0:
        raise ValueError("stage.latent_step_offset must be >= 0")

    if stage.compression_factor < 1:
        raise ValueError("stage.compression_factor must be >= 1")

    if stage.uniform_prob_override is not None and not 0.0 <= stage.uniform_prob_override <= 1.0:
        raise ValueError("stage.uniform_prob_override must be between 0.0 and 1.0")

    if (
        stage.support_mix_policy != "manual"
        and stage.support_mix_policy not in SUPPORT_MIX_POLICY_PRESETS
    ):
        allowed = ", ".join(["manual", *sorted(SUPPORT_MIX_POLICY_PRESETS)])
        raise ValueError(f"stage.support_mix_policy must be one of: {allowed}")

    if stage.uniform_mix_min_total_steps < 0:
        raise ValueError("stage.uniform_mix_min_total_steps must be >= 0")

    if stage.uniform_mix_max_total_steps < 0:
        raise ValueError("stage.uniform_mix_max_total_steps must be >= 0")

    if (
        stage.uniform_mix_min_total_steps > 0
        and stage.uniform_mix_max_total_steps > 0
        and stage.uniform_mix_max_total_steps < stage.uniform_mix_min_total_steps
    ):
        raise ValueError(
            "stage.uniform_mix_max_total_steps must be >= stage.uniform_mix_min_total_steps"
        )

    if stage.retain_text_steps < 0:
        raise ValueError("stage.retain_text_steps must be >= 0")

    if stage.retain_text_steps_min_total_steps < 0:
        raise ValueError("stage.retain_text_steps_min_total_steps must be >= 0")

    for layer_id in stage.replace_layer_ids:
        if layer_id < 0:
            raise ValueError("stage.replace_layer_ids must contain only non-negative integers")

    for source_stage_index in stage.uniform_mix_source_stage_indices:
        if source_stage_index < 0:
            raise ValueError(
                "stage.uniform_mix_source_stage_indices must contain only non-negative integers"
            )

    if (
        (stage.latent_replacement_ratio > 0.0 or (stage.latent_step_count or 0) > 0)
        and not stage.replace_layer_ids
    ):
        raise ValueError(
            "stage.replace_layer_ids must not be empty when the stage activates latent replacement"
        )

    if stage.feedback_mode not in ("direct", "projected", "projected_norm_match"):
        raise ValueError(
            "stage.feedback_mode must be 'direct', 'projected', or 'projected_norm_match'"
        )


def validate_stage_schedule(schedule: StageSchedule) -> None:
    _validate_name(schedule.name, field_name="schedule.name")

    if not schedule.stages:
        raise ValueError("schedule.stages must contain at least one stage")

    if schedule.version < 1:
        raise ValueError("schedule.version must be >= 1")

    if schedule.total_steps is not None:
        _validate_step(schedule.total_steps, field_name="schedule.total_steps")
        if schedule.total_steps == 0:
            raise ValueError("schedule.total_steps must be > 0 when provided")

    ordered = tuple(sorted(schedule.stages, key=lambda stage: stage.start_step))
    if ordered != schedule.stages:
        raise ValueError("schedule.stages must be ordered by start_step")

    if schedule.stages[0].start_step != 0:
        raise ValueError("schedule.stages must start at step 0")

    for index, stage in enumerate(schedule.stages):
        validate_stage_config(stage)

        is_last = index == len(schedule.stages) - 1
        if stage.is_open_ended and not is_last:
            raise ValueError("only the final stage may be open-ended")

        if not is_last:
            next_stage = schedule.stages[index + 1]
            if stage.end_step is None:
                raise ValueError("non-final stages must define end_step")
            if next_stage.start_step != stage.end_step:
                raise ValueError(
                    "schedule stages must be contiguous with next.start_step == current.end_step"
                )

    final_stage = schedule.stages[-1]
    if schedule.total_steps is not None:
        if final_stage.end_step is None:
            return
        if final_stage.end_step != schedule.total_steps:
            raise ValueError(
                "final stage end_step must equal schedule.total_steps when both are defined"
            )


def summarize_stage(stage: StageConfig) -> dict[str, object]:
    """Return a manifest-friendly summary for one stage."""

    return stage.to_summary_dict()


def summarize_schedule(schedule: StageSchedule) -> dict[str, object]:
    """Return a manifest-friendly summary for a full schedule."""

    return schedule.to_summary_dict()


__all__ = [
    "FeedbackMode",
    "StageConfig",
    "StageSchedule",
    "summarize_schedule",
    "summarize_stage",
    "validate_stage_config",
    "validate_stage_schedule",
]
