"""Small MLX Coconut-style causal language model.

This implementation intentionally favors clarity over peak efficiency. Unlike
the official PyTorch path, it does not use a KV cache for latent-token passes.
Instead, it re-runs the full sequence after each latent feedback update. That
is slower, but it keeps the first Apple Silicon bring-up compact and easier to
reason about.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np


LOSS_IGNORE_INDEX = -100


def _rms_norm(x: mx.array) -> mx.array:
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def _build_attention_mask(attention_mask: mx.array | None, seq_len: int) -> mx.array:
    positions = mx.arange(seq_len)
    causal = positions[None, :] > positions[:, None]
    if attention_mask is None:
        blocked = causal.reshape(1, 1, seq_len, seq_len)
    else:
        key_padding = attention_mask[:, None, None, :] == 0
        blocked = causal.reshape(1, 1, seq_len, seq_len) | key_padding
    return mx.where(
        blocked,
        mx.array(float("-inf"), dtype=mx.float32),
        mx.array(0.0, dtype=mx.float32),
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError("dims must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dims // num_heads
        self.q_proj = nn.Linear(dims, dims, bias=False)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims, bias=False)
        self.out_proj = nn.Linear(dims, dims, bias=False)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        batch_size, seq_len, dims = x.shape
        q = self.q_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, dims)
        return self.out_proj(y)


class MLP(nn.Module):
    def __init__(self, dims: int, hidden_mult: int = 4):
        super().__init__()
        hidden_dims = hidden_mult * dims
        self.fc = nn.Linear(dims, hidden_dims, bias=False)
        self.proj = nn.Linear(hidden_dims, dims, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.fc(x)
        x = mx.maximum(x, 0) ** 2
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.attn = CausalSelfAttention(dims, num_heads)
        self.mlp = MLP(dims)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.attn(_rms_norm(x), mask)
        x = x + self.mlp(_rms_norm(x))
        return x


@dataclass(frozen=True, slots=True)
class CoconutModelConfig:
    vocab_size: int
    max_seq_len: int
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    feedback_mode: str = "direct"
    readout_adapter_enabled: bool = False
    readout_adapter_rank: int | None = None


@dataclass(frozen=True, slots=True)
class CoconutOutputs:
    loss: mx.array | None
    logits: mx.array
    hidden_states: mx.array
    latent_passes: int
    layer_hidden_states: dict[int, mx.array] | None = None
    task_logits: mx.array | None = None  # [B, 2] task-specific readout at answer position


class CoconutModel(nn.Module):
    """A small GPT-style MLX model with Coconut latent-token feedback."""

    def __init__(self, config: CoconutModelConfig, *, latent_token_id: int):
        super().__init__()
        self.config = config
        self.latent_token_id = latent_token_id
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.n_embd)
        self.blocks = [
            TransformerBlock(config.n_embd, config.n_head)
            for _ in range(config.n_layer)
        ]
        self.latent_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.readout_adapter = None
        self.readout_adapter_down = None
        self.readout_adapter_up = None
        if config.readout_adapter_enabled:
            adapter_rank = config.readout_adapter_rank
            if adapter_rank is not None and 0 < adapter_rank < config.n_embd:
                self.readout_adapter_down = nn.Linear(config.n_embd, adapter_rank, bias=False)
                self.readout_adapter_up = nn.Linear(adapter_rank, config.n_embd, bias=False)
                rng = np.random.default_rng(0)
                self.readout_adapter_down.weight = mx.array(
                    rng.normal(0.0, 0.02, size=(adapter_rank, config.n_embd)).astype(np.float32)
                )
                self.readout_adapter_up.weight = mx.zeros(
                    (config.n_embd, adapter_rank), dtype=mx.float32
                )
            else:
                self.readout_adapter = nn.Linear(config.n_embd, config.n_embd, bias=False)
                self.readout_adapter.weight = mx.eye(config.n_embd, dtype=mx.float32)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def _encode_inputs(
        self,
        input_ids: mx.array,
        *,
        position_ids: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        if position_ids is None:
            seq_len = input_ids.shape[1]
            position_ids = mx.arange(seq_len, dtype=mx.int32).reshape(1, -1)
            position_ids = mx.broadcast_to(position_ids, input_ids.shape)
        embeddings = self.token_embedding(input_ids) + self.position_embedding(position_ids)
        if attention_mask is not None:
            embeddings = embeddings * attention_mask[..., None]
        return embeddings

    def _forward_from_embeddings(
        self,
        inputs_embeds: mx.array,
        *,
        attention_mask: mx.array | None = None,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array, dict[int, mx.array] | None]:
        _, seq_len, _ = inputs_embeds.shape
        mask = _build_attention_mask(attention_mask, seq_len)
        capture_set = {int(layer) for layer in capture_layers or ()}
        captured: dict[int, mx.array] | None = {} if capture_set else None
        x = _rms_norm(inputs_embeds)
        for layer_index, block in enumerate(self.blocks, start=1):
            x = block(x, mask)
            if captured is not None and layer_index in capture_set and layer_index != len(self.blocks):
                captured[layer_index] = x
        hidden = _rms_norm(x)
        if self.readout_adapter is not None:
            hidden = self.readout_adapter(hidden)
        elif self.readout_adapter_down is not None and self.readout_adapter_up is not None:
            hidden = hidden + self.readout_adapter_up(self.readout_adapter_down(hidden))
        if captured is not None and len(self.blocks) in capture_set:
            captured[len(self.blocks)] = hidden
        logits = self.lm_head(hidden).astype(mx.float32)
        logits = 15.0 * mx.tanh(logits / 15.0)
        return logits, hidden, captured

    def _apply_feedback_mode(
        self,
        shifted_hidden: mx.array,
        *,
        inputs_embeds: mx.array,
        feedback_mode: str,
    ) -> tuple[mx.array | None, mx.array]:
        if feedback_mode == "direct":
            return None, shifted_hidden
        projected_hidden = self.latent_proj(shifted_hidden)
        if feedback_mode == "projected":
            return projected_hidden, projected_hidden
        if feedback_mode == "projected_norm_match":
            projected_norms = mx.sqrt(
                mx.sum(projected_hidden * projected_hidden, axis=-1, keepdims=True) + 1e-8
            )
            input_norms = mx.sqrt(
                mx.sum(inputs_embeds * inputs_embeds, axis=-1, keepdims=True) + 1e-8
            )
            scaled_hidden = projected_hidden * (
                input_norms / mx.maximum(projected_norms, 1e-8)
            )
            return projected_hidden, scaled_hidden
        raise ValueError(
            "feedback_mode must be 'direct', 'projected', or 'projected_norm_match'"
        )

    def __call__(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
        position_ids: mx.array | None = None,
        labels: mx.array | None = None,
        latent_positions: Sequence[Sequence[int]] | None = None,
        feedback_mode: str | None = None,
        capture_layers: Sequence[int] | None = None,
    ) -> CoconutOutputs:
        feedback = feedback_mode or self.config.feedback_mode
        if feedback not in {"direct", "projected", "projected_norm_match"}:
            raise ValueError(
                "feedback_mode must be 'direct', 'projected', or 'projected_norm_match'"
            )
        normalized_capture_layers = tuple(sorted({int(layer) for layer in capture_layers or ()}))
        if any(layer <= 0 or layer > len(self.blocks) for layer in normalized_capture_layers):
            raise ValueError(
                f"capture_layers must be between 1 and {len(self.blocks)} inclusive"
            )

        inputs_embeds = self._encode_inputs(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )

        latent_positions = latent_positions or ()
        max_latent_count = max((len(row) for row in latent_positions), default=0)

        for pass_index in range(max_latent_count):
            _, hidden, _ = self._forward_from_embeddings(
                inputs_embeds,
                attention_mask=attention_mask,
            )
            shifted_hidden = mx.concatenate(
                [hidden[:, :1, :], hidden[:, :-1, :]],
                axis=1,
            )
            _, shifted_hidden = self._apply_feedback_mode(
                shifted_hidden,
                inputs_embeds=inputs_embeds,
                feedback_mode=feedback,
            )

            replacement_mask = [
                [
                    pass_index < len(row_positions) and token_index == row_positions[pass_index]
                    for token_index in range(input_ids.shape[1])
                ]
                for row_positions in latent_positions
            ]
            if replacement_mask:
                inputs_embeds = mx.where(
                    mx.array(replacement_mask, dtype=mx.bool_)[..., None],
                    shifted_hidden,
                    inputs_embeds,
                )
                if attention_mask is not None:
                    inputs_embeds = inputs_embeds * attention_mask[..., None]

        logits, hidden, layer_hidden_states = self._forward_from_embeddings(
            inputs_embeds,
            attention_mask=attention_mask,
            capture_layers=normalized_capture_layers,
        )

        loss = None
        if labels is not None:
            shifted_logits = logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
            valid = shifted_labels != LOSS_IGNORE_INDEX
            safe_labels = mx.where(valid, shifted_labels, mx.zeros_like(shifted_labels))
            ce = nn.losses.cross_entropy(shifted_logits, safe_labels, reduction="none")
            ce = ce * valid
            denom = mx.maximum(mx.sum(valid), 1)
            loss = mx.sum(ce) / denom

        return CoconutOutputs(
            loss=loss,
            logits=logits,
            hidden_states=hidden,
            latent_passes=max_latent_count,
            layer_hidden_states=layer_hidden_states,
        )

    def measure_feedback_telemetry(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
        position_ids: mx.array | None = None,
        latent_positions: Sequence[Sequence[int]] | None = None,
        feedback_mode: str | None = None,
    ) -> dict[str, object]:
        feedback = feedback_mode or self.config.feedback_mode
        if feedback not in {"direct", "projected", "projected_norm_match"}:
            raise ValueError(
                "feedback_mode must be 'direct', 'projected', or 'projected_norm_match'"
            )

        inputs_embeds = self._encode_inputs(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        latent_positions = latent_positions or ()
        max_latent_count = max((len(row) for row in latent_positions), default=0)
        if max_latent_count == 0:
            return {
                "latent_passes": 0,
                "measured_positions": 0,
                "input_embedding_norm_mean": 0.0,
                "feedback_hidden_norm_mean": 0.0,
                "applied_feedback_norm_mean": 0.0,
                "projected_feedback_norm_mean": None,
                "feedback_to_embedding_ratio_mean": None,
                "pass_breakdown": [],
            }

        pass_breakdown: list[dict[str, object]] = []
        input_norm_weighted = 0.0
        hidden_norm_weighted = 0.0
        applied_norm_weighted = 0.0
        projected_norm_weighted = 0.0
        ratio_weighted = 0.0
        ratio_count = 0
        total_positions = 0

        for pass_index in range(max_latent_count):
            _, hidden, _ = self._forward_from_embeddings(
                inputs_embeds,
                attention_mask=attention_mask,
            )
            shifted_hidden = mx.concatenate(
                [hidden[:, :1, :], hidden[:, :-1, :]],
                axis=1,
            )
            projected_hidden, applied_hidden = self._apply_feedback_mode(
                shifted_hidden,
                inputs_embeds=inputs_embeds,
                feedback_mode=feedback,
            )
            if projected_hidden is None:
                projected_hidden = shifted_hidden

            replacement_mask = mx.array(
                [
                    [
                        pass_index < len(row_positions) and token_index == row_positions[pass_index]
                        for token_index in range(input_ids.shape[1])
                    ]
                    for row_positions in latent_positions
                ],
                dtype=mx.bool_,
            )
            measured_positions = int(mx.sum(replacement_mask).item())
            if measured_positions > 0:
                input_norms = mx.sqrt(mx.sum(inputs_embeds * inputs_embeds, axis=-1) + 1e-8)
                hidden_norms = mx.sqrt(mx.sum(shifted_hidden * shifted_hidden, axis=-1) + 1e-8)
                applied_norms = mx.sqrt(mx.sum(applied_hidden * applied_hidden, axis=-1) + 1e-8)
                projected_norms = mx.sqrt(
                    mx.sum(projected_hidden * projected_hidden, axis=-1) + 1e-8
                )
                mask_f = replacement_mask.astype(mx.float32)
                denom = mx.array(float(measured_positions), dtype=mx.float32)
                input_mean = float((mx.sum(input_norms * mask_f) / denom).item())
                hidden_mean = float((mx.sum(hidden_norms * mask_f) / denom).item())
                applied_mean = float((mx.sum(applied_norms * mask_f) / denom).item())
                projected_mean = float((mx.sum(projected_norms * mask_f) / denom).item())
                ratio_mean = (
                    float(
                        (
                            mx.sum(
                                (applied_norms / mx.maximum(input_norms, 1e-8))
                                * mask_f
                            )
                            / denom
                        ).item()
                    )
                    if measured_positions > 0
                    else None
                )

                total_positions += measured_positions
                input_norm_weighted += input_mean * measured_positions
                hidden_norm_weighted += hidden_mean * measured_positions
                applied_norm_weighted += applied_mean * measured_positions
                projected_norm_weighted += projected_mean * measured_positions
                if ratio_mean is not None:
                    ratio_weighted += ratio_mean * measured_positions
                    ratio_count += measured_positions
            else:
                input_mean = 0.0
                hidden_mean = 0.0
                applied_mean = 0.0
                projected_mean = 0.0
                ratio_mean = None

            pass_breakdown.append(
                {
                    "pass_index": pass_index,
                    "measured_positions": measured_positions,
                    "input_embedding_norm_mean": round(input_mean, 6),
                    "feedback_hidden_norm_mean": round(hidden_mean, 6),
                    "applied_feedback_norm_mean": round(applied_mean, 6),
                    "projected_feedback_norm_mean": round(projected_mean, 6),
                    "feedback_to_embedding_ratio_mean": (
                        round(ratio_mean, 6) if ratio_mean is not None else None
                    ),
                }
            )

            inputs_embeds = mx.where(
                replacement_mask[..., None],
                applied_hidden,
                inputs_embeds,
            )
            if attention_mask is not None:
                inputs_embeds = inputs_embeds * attention_mask[..., None]

        if total_positions == 0:
            return {
                "latent_passes": max_latent_count,
                "measured_positions": 0,
                "input_embedding_norm_mean": 0.0,
                "feedback_hidden_norm_mean": 0.0,
                "applied_feedback_norm_mean": 0.0,
                "projected_feedback_norm_mean": None if feedback == "direct" else 0.0,
                "feedback_to_embedding_ratio_mean": None,
                "pass_breakdown": pass_breakdown,
            }

        return {
            "latent_passes": max_latent_count,
            "measured_positions": total_positions,
            "input_embedding_norm_mean": round(input_norm_weighted / total_positions, 6),
            "feedback_hidden_norm_mean": round(hidden_norm_weighted / total_positions, 6),
            "applied_feedback_norm_mean": round(applied_norm_weighted / total_positions, 6),
            "projected_feedback_norm_mean": (
                round(projected_norm_weighted / total_positions, 6)
                if feedback != "direct"
                else None
            ),
            "feedback_to_embedding_ratio_mean": (
                round(ratio_weighted / ratio_count, 6) if ratio_count > 0 else None
            ),
            "pass_breakdown": pass_breakdown,
        }

    def generate(
        self,
        input_ids: Sequence[int],
        *,
        latent_positions: Sequence[Sequence[int]] | None = None,
        feedback_mode: str | None = None,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> list[int]:
        tokens = list(input_ids)
        for _ in range(max_new_tokens):
            model_input = mx.array([tokens], dtype=mx.int32)
            attention_mask = mx.ones_like(model_input)
            position_ids = mx.arange(model_input.shape[1], dtype=mx.int32).reshape(1, -1)
            outputs = self(
                model_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                latent_positions=latent_positions,
                feedback_mode=feedback_mode,
            )
            next_token = int(mx.argmax(outputs.logits[0, -1], axis=-1).item())
            tokens.append(next_token)
            if eos_token_id is not None and next_token == eos_token_id:
                break
        return tokens


__all__ = [
    "CoconutModel",
    "CoconutModelConfig",
    "CoconutOutputs",
    "LOSS_IGNORE_INDEX",
]
