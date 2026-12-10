"""Mistral-compatible Coconut model family and pretrained weight loading."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .model import CoconutOutputs, LOSS_IGNORE_INDEX
from .tokenizer import CoconutTokenizer, DEFAULT_MISTRAL_TOKENIZER_FILENAME

TRACK_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MISTRAL_CACHE_ROOT = TRACK_DIR / "model_cache" / "mistral"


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


@dataclass(frozen=True, slots=True)
class MistralCoconutConfig:
    vocab_size: int
    max_seq_len: int
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    intermediate_size: int
    head_dim: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    feedback_mode: str = "direct"
    readout_adapter_enabled: bool = False
    readout_adapter_rank: int | None = None


@dataclass(frozen=True, slots=True)
class MistralResolvedAssets:
    config_path: Path
    params_path: Path
    tokenizer_path: Path


class MistralRMSNorm(nn.Module):
    def __init__(self, dims: int, *, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        normalized = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return normalized * self.weight


class MistralSelfAttention(nn.Module):
    def __init__(
        self,
        dims: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        rope_theta: float,
    ):
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError("dims must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.repeats = num_heads // num_kv_heads
        self.wq = nn.Linear(dims, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(dims, num_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(dims, num_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(num_heads * head_dim, dims, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=True, base=rope_theta)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        batch_size, seq_len, _ = x.shape
        q = self.wq(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.wk(x).reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.wv(x).reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = self.rope(q)
        k = self.rope(k)

        if self.repeats > 1:
            q_groups = []
            k_groups = []
            v_groups = []
            for head_index in range(self.num_kv_heads):
                k_slice = k[:, head_index : head_index + 1, :, :]
                v_slice = v[:, head_index : head_index + 1, :, :]
                for _ in range(self.repeats):
                    k_groups.append(k_slice)
                    v_groups.append(v_slice)
            k = mx.concatenate(k_groups, axis=1)
            v = mx.concatenate(v_groups, axis=1)

        scale = 1.0 / math.sqrt(self.head_dim)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        return self.wo(y)


class MistralMLP(nn.Module):
    def __init__(self, dims: int, hidden_dims: int):
        super().__init__()
        self.w1 = nn.Linear(dims, hidden_dims, bias=False)
        self.w2 = nn.Linear(hidden_dims, dims, bias=False)
        self.w3 = nn.Linear(dims, hidden_dims, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class MistralBlock(nn.Module):
    def __init__(self, config: MistralCoconutConfig):
        super().__init__()
        self.attention = MistralSelfAttention(
            config.n_embd,
            config.n_head,
            config.n_kv_head,
            config.head_dim,
            rope_theta=config.rope_theta,
        )
        self.attention_norm = MistralRMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.ffn_norm = MistralRMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.feed_forward = MistralMLP(config.n_embd, config.intermediate_size)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = x + self.attention(self.attention_norm(x), mask)
        return h + self.feed_forward(self.ffn_norm(h))


class MistralCoconutModel(nn.Module):
    """Mistral-compatible MLX Coconut model suitable for pretrained init."""

    def __init__(self, config: MistralCoconutConfig, *, latent_token_id: int):
        super().__init__()
        self.config = config
        self.latent_token_id = latent_token_id
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [MistralBlock(config) for _ in range(config.n_layer)]
        self.latent_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.norm = MistralRMSNorm(config.n_embd, eps=config.rms_norm_eps)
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
        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def _encode_inputs(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        embeddings = self.token_embedding(input_ids)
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
        x = inputs_embeds
        for layer_index, block in enumerate(self.blocks, start=1):
            x = block(x, mask)
            if captured is not None and layer_index in capture_set and layer_index != len(self.blocks):
                captured[layer_index] = x
        hidden = self.norm(x)
        if self.readout_adapter is not None:
            hidden = self.readout_adapter(hidden)
        elif self.readout_adapter_down is not None and self.readout_adapter_up is not None:
            hidden = hidden + self.readout_adapter_up(self.readout_adapter_down(hidden))
        if captured is not None and len(self.blocks) in capture_set:
            captured[len(self.blocks)] = hidden
        logits = self.output(hidden).astype(mx.float32)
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
        del position_ids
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
        del position_ids
        feedback = feedback_mode or self.config.feedback_mode
        if feedback not in {"direct", "projected", "projected_norm_match"}:
            raise ValueError(
                "feedback_mode must be 'direct', 'projected', or 'projected_norm_match'"
            )

        inputs_embeds = self._encode_inputs(
            input_ids,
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
            outputs = self(
                model_input,
                attention_mask=attention_mask,
                latent_positions=latent_positions,
                feedback_mode=feedback_mode,
            )
            next_token = int(mx.argmax(outputs.logits[0, -1], axis=-1).item())
            tokens.append(next_token)
            if eos_token_id is not None and next_token == eos_token_id:
                break
        return tokens


def load_pretrained_mistral_coconut_model(
    *,
    model_id: str,
    revision: str | None,
    tokenizer: CoconutTokenizer,
    max_seq_len: int,
    latent_token_id: int,
    extra_token_init_text: str = "<<",
    quantization_bits: int | None = None,
    quantization_group_size: int | None = None,
    quantization_mode: str | None = None,
    quantized_cache_root: Path | None = None,
    readout_adapter_enabled: bool = False,
    readout_adapter_rank: int | None = None,
) -> tuple[MistralCoconutModel, dict[str, Any]]:
    """Build a Mistral-compatible Coconut model and load official weights."""

    assets = _resolve_mistral_assets(model_id=model_id, revision=revision)
    raw_config = json.loads(assets.config_path.read_text(encoding="utf-8"))
    raw_params = json.loads(assets.params_path.read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "mistral":
        raise ValueError(
            f"pretrained_model_id {model_id!r} is not a Mistral-family checkpoint"
        )

    source_vocab_size = int(raw_config["vocab_size"])
    source_max_seq_len = int(raw_config["max_position_embeddings"])
    if max_seq_len > source_max_seq_len:
        raise ValueError(
            f"seq_len={max_seq_len} exceeds pretrained max positions {source_max_seq_len}"
        )
    if tokenizer.n_vocab < source_vocab_size:
        raise ValueError("target tokenizer vocab is smaller than the pretrained vocab")

    init_token_ids = tokenizer.encode_plain(extra_token_init_text)
    init_token_id = (
        init_token_ids[0]
        if init_token_ids and init_token_ids[0] < source_vocab_size
        else tokenizer.eos_token_id
    )

    model_config = MistralCoconutConfig(
        vocab_size=tokenizer.n_vocab,
        max_seq_len=max_seq_len,
        n_layer=int(raw_config["num_hidden_layers"]),
        n_head=int(raw_config["num_attention_heads"]),
        n_kv_head=int(raw_config["num_key_value_heads"]),
        n_embd=int(raw_config["hidden_size"]),
        intermediate_size=int(raw_config["intermediate_size"]),
        head_dim=int(raw_params["head_dim"]),
        rms_norm_eps=float(raw_config.get("rms_norm_eps", 1e-5)),
        rope_theta=float(raw_config.get("rope_theta", 1000000.0)),
        readout_adapter_enabled=readout_adapter_enabled,
        readout_adapter_rank=readout_adapter_rank,
    )
    quantization_requested = (
        quantization_bits is not None
        and quantization_group_size is not None
        and quantization_mode is not None
    )
    if quantization_requested:
        expected_cache_dir = _quantized_cache_dir(
            model_id=model_id,
            revision=revision,
            target_vocab_size=tokenizer.n_vocab,
            init_token_id=init_token_id,
            bits=quantization_bits,
            group_size=quantization_group_size,
            mode=quantization_mode,
            cache_root=quantized_cache_root,
            readout_adapter_enabled=readout_adapter_enabled,
            readout_adapter_rank=readout_adapter_rank,
        )
        cache_dir = expected_cache_dir
        cache_weights_path = cache_dir / "weights.safetensors"
        cache_metadata_path = cache_dir / "quantization.json"
        if not (cache_weights_path.exists() and cache_metadata_path.exists()):
            compatible_cache_dir = _find_compatible_quantized_cache(
                model_id=model_id,
                revision=revision,
                target_vocab_size=tokenizer.n_vocab,
                init_token_id=init_token_id,
                bits=quantization_bits,
                group_size=quantization_group_size,
                mode=quantization_mode,
                cache_root=quantized_cache_root,
                readout_adapter_enabled=readout_adapter_enabled,
                readout_adapter_rank=readout_adapter_rank,
            )
            if compatible_cache_dir is not None:
                cache_dir = compatible_cache_dir
                cache_weights_path = cache_dir / "weights.safetensors"
                cache_metadata_path = cache_dir / "quantization.json"
        if cache_weights_path.exists() and cache_metadata_path.exists():
            model = _build_quantized_mistral_model(
                model_config=model_config,
                latent_token_id=latent_token_id,
                bits=quantization_bits,
                group_size=quantization_group_size,
                mode=quantization_mode,
            )
            model.load_weights(str(cache_weights_path))
            return model, {
                "model_family": "mistral",
                "pretrained_model_id": model_id,
                "pretrained_revision": revision,
                "pretrained_source_vocab_size": source_vocab_size,
                "pretrained_source_max_seq_len": source_max_seq_len,
                "pretrained_config_path": str(assets.config_path),
                "pretrained_params_path": str(assets.params_path),
                "pretrained_extra_token_init_text": extra_token_init_text,
                "pretrained_extra_token_init_id": init_token_id,
                "pretrained_weight_path": str(cache_weights_path),
                "quantized_cache_dir": str(cache_dir),
                "quantized_cache_hit": True,
                "quantized_cache_legacy_hit": cache_dir != expected_cache_dir,
                "quantization_bits": quantization_bits,
                "quantization_group_size": quantization_group_size,
                "quantization_mode": quantization_mode,
                "readout_adapter_enabled": readout_adapter_enabled,
                "readout_adapter_rank": readout_adapter_rank,
            }

        if readout_adapter_enabled:
            expected_base_cache_dir = _quantized_cache_dir(
                model_id=model_id,
                revision=revision,
                target_vocab_size=tokenizer.n_vocab,
                init_token_id=init_token_id,
                bits=quantization_bits,
                group_size=quantization_group_size,
                mode=quantization_mode,
                cache_root=quantized_cache_root,
                readout_adapter_enabled=False,
                readout_adapter_rank=None,
            )
            base_cache_dir = expected_base_cache_dir
            base_cache_weights_path = base_cache_dir / "weights.safetensors"
            base_cache_metadata_path = base_cache_dir / "quantization.json"
            if not (base_cache_weights_path.exists() and base_cache_metadata_path.exists()):
                compatible_base_cache_dir = _find_compatible_quantized_cache(
                    model_id=model_id,
                    revision=revision,
                    target_vocab_size=tokenizer.n_vocab,
                    init_token_id=init_token_id,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                    cache_root=quantized_cache_root,
                    readout_adapter_enabled=False,
                    readout_adapter_rank=None,
                )
                if compatible_base_cache_dir is not None:
                    base_cache_dir = compatible_base_cache_dir
                    base_cache_weights_path = base_cache_dir / "weights.safetensors"
                    base_cache_metadata_path = base_cache_dir / "quantization.json"
            if base_cache_weights_path.exists() and base_cache_metadata_path.exists():
                model = _build_quantized_mistral_model(
                    model_config=model_config,
                    latent_token_id=latent_token_id,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                )
                model.load_weights(str(base_cache_weights_path), strict=False)
                model.load_weights(
                    [
                        (name, mx.array(value))
                        for name, value in _readout_adapter_initial_weights(model_config)
                    ],
                    strict=False,
                )
                cache_dir = _quantized_cache_dir(
                    model_id=model_id,
                    revision=revision,
                    target_vocab_size=tokenizer.n_vocab,
                    init_token_id=init_token_id,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                    cache_root=quantized_cache_root,
                    readout_adapter_enabled=True,
                    readout_adapter_rank=readout_adapter_rank,
                )
                cache_weights_path = cache_dir / "weights.safetensors"
                _write_quantized_cache(
                    cache_dir=cache_dir,
                    cache_weights_path=cache_weights_path,
                    model=model,
                    source_model_id=model_id,
                    source_revision=revision,
                    config_path=assets.config_path,
                    params_path=assets.params_path,
                    tokenizer_path=assets.tokenizer_path,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                    target_vocab_size=tokenizer.n_vocab,
                    init_token_id=init_token_id,
                    readout_adapter_enabled=True,
                    readout_adapter_rank=readout_adapter_rank,
                )
                return model, {
                    "model_family": "mistral",
                    "pretrained_model_id": model_id,
                    "pretrained_revision": revision,
                    "pretrained_source_vocab_size": source_vocab_size,
                    "pretrained_source_max_seq_len": source_max_seq_len,
                    "pretrained_config_path": str(assets.config_path),
                    "pretrained_params_path": str(assets.params_path),
                    "pretrained_weight_path": str(cache_weights_path),
                    "pretrained_extra_token_init_text": extra_token_init_text,
                    "pretrained_extra_token_init_id": init_token_id,
                    "quantized_cache_dir": str(cache_dir),
                    "quantized_cache_hit": False,
                    "quantized_cache_seeded_from_base": True,
                    "quantization_bits": quantization_bits,
                    "quantization_group_size": quantization_group_size,
                    "quantization_mode": quantization_mode,
                    "readout_adapter_enabled": readout_adapter_enabled,
                    "readout_adapter_rank": readout_adapter_rank,
                }
        else:
            compatible_adapter_cache_dir = _find_compatible_quantized_cache_with_any_adapter(
                model_id=model_id,
                revision=revision,
                target_vocab_size=tokenizer.n_vocab,
                init_token_id=init_token_id,
                bits=quantization_bits,
                group_size=quantization_group_size,
                mode=quantization_mode,
                cache_root=quantized_cache_root,
            )
            if compatible_adapter_cache_dir is not None:
                adapter_cache_weights_path = compatible_adapter_cache_dir / "weights.safetensors"
                model = _build_quantized_mistral_model(
                    model_config=model_config,
                    latent_token_id=latent_token_id,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                )
                model.load_weights(str(adapter_cache_weights_path), strict=False)
                cache_dir = _quantized_cache_dir(
                    model_id=model_id,
                    revision=revision,
                    target_vocab_size=tokenizer.n_vocab,
                    init_token_id=init_token_id,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                    cache_root=quantized_cache_root,
                    readout_adapter_enabled=False,
                    readout_adapter_rank=None,
                )
                cache_weights_path = cache_dir / "weights.safetensors"
                _write_quantized_cache(
                    cache_dir=cache_dir,
                    cache_weights_path=cache_weights_path,
                    model=model,
                    source_model_id=model_id,
                    source_revision=revision,
                    config_path=assets.config_path,
                    params_path=assets.params_path,
                    tokenizer_path=assets.tokenizer_path,
                    bits=quantization_bits,
                    group_size=quantization_group_size,
                    mode=quantization_mode,
                    target_vocab_size=tokenizer.n_vocab,
                    init_token_id=init_token_id,
                    readout_adapter_enabled=False,
                    readout_adapter_rank=None,
                )
                return model, {
                    "model_family": "mistral",
                    "pretrained_model_id": model_id,
                    "pretrained_revision": revision,
                    "pretrained_source_vocab_size": source_vocab_size,
                    "pretrained_source_max_seq_len": source_max_seq_len,
                    "pretrained_config_path": str(assets.config_path),
                    "pretrained_params_path": str(assets.params_path),
                    "pretrained_weight_path": str(cache_weights_path),
                    "pretrained_extra_token_init_text": extra_token_init_text,
                    "pretrained_extra_token_init_id": init_token_id,
                    "quantized_cache_dir": str(cache_dir),
                    "quantized_cache_hit": False,
                    "quantized_cache_seeded_from_adapter": True,
                    "quantization_bits": quantization_bits,
                    "quantization_group_size": quantization_group_size,
                    "quantization_mode": quantization_mode,
                    "readout_adapter_enabled": readout_adapter_enabled,
                    "readout_adapter_rank": readout_adapter_rank,
                }

    weight_path = _resolve_mistral_asset(
        model_id=model_id,
        revision=revision,
        filename="consolidated.safetensors",
    )

    if quantization_requested:
        model = _build_quantized_mistral_model(
            model_config=model_config,
            latent_token_id=latent_token_id,
            bits=quantization_bits,
            group_size=quantization_group_size,
            mode=quantization_mode,
        )
        _stream_load_quantized_mistral_weights(
            model=model,
            weight_path=weight_path,
            model_config=model_config,
            target_vocab_size=tokenizer.n_vocab,
            init_token_id=init_token_id,
            bits=quantization_bits,
            group_size=quantization_group_size,
            mode=quantization_mode,
        )
        cache_dir = _quantized_cache_dir(
            model_id=model_id,
            revision=revision,
            target_vocab_size=tokenizer.n_vocab,
            init_token_id=init_token_id,
            bits=quantization_bits,
            group_size=quantization_group_size,
            mode=quantization_mode,
            cache_root=quantized_cache_root,
            readout_adapter_enabled=readout_adapter_enabled,
            readout_adapter_rank=readout_adapter_rank,
        )
        cache_weights_path = cache_dir / "weights.safetensors"
        _write_quantized_cache(
            cache_dir=cache_dir,
            cache_weights_path=cache_weights_path,
            model=model,
            source_model_id=model_id,
            source_revision=revision,
            config_path=assets.config_path,
            params_path=assets.params_path,
            tokenizer_path=assets.tokenizer_path,
            bits=quantization_bits,
            group_size=quantization_group_size,
            mode=quantization_mode,
            target_vocab_size=tokenizer.n_vocab,
            init_token_id=init_token_id,
            readout_adapter_enabled=readout_adapter_enabled,
            readout_adapter_rank=readout_adapter_rank,
        )
        return model, {
            "model_family": "mistral",
            "pretrained_model_id": model_id,
            "pretrained_revision": revision,
            "pretrained_source_vocab_size": source_vocab_size,
            "pretrained_source_max_seq_len": source_max_seq_len,
            "pretrained_config_path": str(assets.config_path),
            "pretrained_params_path": str(assets.params_path),
            "pretrained_weight_path": str(cache_weights_path),
            "pretrained_source_weight_path": str(weight_path),
            "pretrained_extra_token_init_text": extra_token_init_text,
            "pretrained_extra_token_init_id": init_token_id,
            "quantized_cache_dir": str(cache_dir),
            "quantized_cache_hit": False,
            "quantization_bits": quantization_bits,
            "quantization_group_size": quantization_group_size,
            "quantization_mode": quantization_mode,
            "readout_adapter_enabled": readout_adapter_enabled,
            "readout_adapter_rank": readout_adapter_rank,
        }

    model = MistralCoconutModel(model_config, latent_token_id=latent_token_id)
    _stream_load_dense_mistral_weights(
        model=model,
        weight_path=weight_path,
        model_config=model_config,
        target_vocab_size=tokenizer.n_vocab,
        init_token_id=init_token_id,
    )

    metadata = {
        "model_family": "mistral",
        "pretrained_model_id": model_id,
        "pretrained_revision": revision,
        "pretrained_source_vocab_size": source_vocab_size,
        "pretrained_source_max_seq_len": source_max_seq_len,
        "pretrained_weight_path": str(weight_path),
        "pretrained_config_path": str(assets.config_path),
        "pretrained_params_path": str(assets.params_path),
        "pretrained_extra_token_init_text": extra_token_init_text,
        "pretrained_extra_token_init_id": init_token_id,
        "readout_adapter_enabled": readout_adapter_enabled,
        "readout_adapter_rank": readout_adapter_rank,
    }
    return model, metadata


def _resolve_mistral_asset(
    *,
    model_id: str,
    revision: str | None,
    filename: str,
) -> Path:
    from huggingface_hub import hf_hub_download

    model_root = Path(model_id).expanduser()
    if model_root.is_dir():
        asset_path = model_root / filename
        if not asset_path.exists():
            raise FileNotFoundError(
                f"local pretrained folder {model_root} does not contain {filename}"
            )
        return asset_path

    fallback_dir = DEFAULT_MISTRAL_CACHE_ROOT / "_downloads" / hashlib.sha1(
        f"{model_id}|{revision or 'main'}".encode("utf-8")
    ).hexdigest()[:16]
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback_path = fallback_dir / filename
    partial_path = fallback_dir / f"{filename}.partial"
    revision_ref = revision or "main"

    if fallback_path.exists():
        return fallback_path

    if partial_path.exists():
        _resume_mistral_asset_download(
            model_id=model_id,
            revision_ref=revision_ref,
            filename=filename,
            partial_path=partial_path,
        )
        partial_path.replace(fallback_path)
        return fallback_path

    try:
        return Path(
            hf_hub_download(
                repo_id=model_id,
                filename=filename,
                revision=revision,
            )
        )
    except Exception:
        _resume_mistral_asset_download(
            model_id=model_id,
            revision_ref=revision_ref,
            filename=filename,
            partial_path=partial_path,
        )
        partial_path.replace(fallback_path)
        return fallback_path


def _resume_mistral_asset_download(
    *,
    model_id: str,
    revision_ref: str,
    filename: str,
    partial_path: Path,
) -> None:
    asset_url = f"https://huggingface.co/{model_id}/resolve/{revision_ref}/{filename}"
    resolved_ip = _resolve_host_via_public_dns("huggingface.co")
    command = [
        "curl",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "20",
        "--continue-at",
        "-",
        "--resolve",
        f"huggingface.co:443:{resolved_ip}",
        "--output",
        str(partial_path),
        asset_url,
    ]
    subprocess.run(command, check=True)


def _resolve_host_via_public_dns(hostname: str) -> str:
    result = subprocess.run(
        ["nslookup", hostname, "1.1.1.1"],
        check=True,
        capture_output=True,
        text=True,
    )
    candidates: list[str] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("Address:"):
            continue
        _, value = line.split(":", 1)
        candidate = value.strip()
        if candidate and "#" not in candidate:
            candidates.append(candidate)
    if not candidates:
        raise RuntimeError(f"failed to resolve {hostname!r} via public DNS")
    return candidates[0]


def _resolve_mistral_assets(
    *,
    model_id: str,
    revision: str | None,
) -> MistralResolvedAssets:
    return MistralResolvedAssets(
        config_path=_resolve_mistral_asset(
            model_id=model_id,
            revision=revision,
            filename="config.json",
        ),
        params_path=_resolve_mistral_asset(
            model_id=model_id,
            revision=revision,
            filename="params.json",
        ),
        tokenizer_path=_resolve_mistral_asset(
            model_id=model_id,
            revision=revision,
            filename=DEFAULT_MISTRAL_TOKENIZER_FILENAME,
        ),
    )


def _quantized_cache_dir(
    *,
    model_id: str,
    revision: str | None,
    target_vocab_size: int,
    init_token_id: int,
    bits: int,
    group_size: int,
    mode: str,
    cache_root: Path | None,
    readout_adapter_enabled: bool = False,
    readout_adapter_rank: int | None = None,
) -> Path:
    root = (cache_root or DEFAULT_MISTRAL_CACHE_ROOT).expanduser()
    key = hashlib.sha1(
        (
            f"{model_id}|{revision or 'default'}|"
            f"vocab={target_vocab_size}|init={init_token_id}|"
            f"bits={bits}|group={group_size}|mode={mode}|"
            f"readout_adapter={int(readout_adapter_enabled)}|"
            f"readout_adapter_rank={readout_adapter_rank or 0}"
        ).encode("utf-8")
    ).hexdigest()[:16]
    return root / key


def _find_compatible_quantized_cache(
    *,
    model_id: str,
    revision: str | None,
    target_vocab_size: int,
    init_token_id: int,
    bits: int,
    group_size: int,
    mode: str,
    cache_root: Path | None,
    readout_adapter_enabled: bool = False,
    readout_adapter_rank: int | None = None,
) -> Path | None:
    root = (cache_root or DEFAULT_MISTRAL_CACHE_ROOT).expanduser()
    if not root.exists():
        return None
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        metadata_path = candidate / "quantization.json"
        weights_path = candidate / "weights.safetensors"
        if not metadata_path.exists() or not weights_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if metadata.get("source_model_id") != model_id:
            continue
        if metadata.get("source_revision") != revision:
            continue
        if int(metadata.get("bits", -1)) != bits:
            continue
        if int(metadata.get("group_size", -1)) != group_size:
            continue
        if str(metadata.get("mode")) != mode:
            continue
        if int(metadata.get("target_vocab_size", -1)) != target_vocab_size:
            continue
        if int(metadata.get("init_token_id", -1)) != init_token_id:
            continue
        if bool(metadata.get("readout_adapter_enabled", False)) != readout_adapter_enabled:
            continue
        metadata_rank = metadata.get("readout_adapter_rank")
        if metadata_rank is None:
            metadata_rank = 0
        requested_rank = readout_adapter_rank or 0
        if int(metadata_rank) != requested_rank:
            continue
        return candidate
    return None


def _find_compatible_quantized_cache_with_any_adapter(
    *,
    model_id: str,
    revision: str | None,
    target_vocab_size: int,
    init_token_id: int,
    bits: int,
    group_size: int,
    mode: str,
    cache_root: Path | None,
) -> Path | None:
    root = (cache_root or DEFAULT_MISTRAL_CACHE_ROOT).expanduser()
    if not root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        metadata_path = candidate / "quantization.json"
        weights_path = candidate / "weights.safetensors"
        if not metadata_path.exists() or not weights_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if metadata.get("source_model_id") != model_id:
            continue
        if metadata.get("source_revision") != revision:
            continue
        if int(metadata.get("bits", -1)) != bits:
            continue
        if int(metadata.get("group_size", -1)) != group_size:
            continue
        if str(metadata.get("mode")) != mode:
            continue
        if int(metadata.get("target_vocab_size", -1)) != target_vocab_size:
            continue
        if int(metadata.get("init_token_id", -1)) != init_token_id:
            continue
        if not bool(metadata.get("readout_adapter_enabled", False)):
            continue
        adapter_rank = metadata.get("readout_adapter_rank")
        if adapter_rank is None:
            adapter_rank = 0
        candidates.append((int(adapter_rank), candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _build_quantized_mistral_model(
    *,
    model_config: MistralCoconutConfig,
    latent_token_id: int,
    bits: int,
    group_size: int,
    mode: str,
) -> MistralCoconutModel:
    model = MistralCoconutModel(model_config, latent_token_id=latent_token_id)
    nn.quantize(
        model,
        bits=bits,
        group_size=group_size,
        mode=mode,
        class_predicate=lambda path, module: (
            False
            if (
                path.endswith("latent_proj")
                or path.endswith("readout_adapter")
                or path.endswith("readout_adapter_down")
                or path.endswith("readout_adapter_up")
            )
            else hasattr(module, "to_quantized")
        ),
    )
    return model


def _readout_adapter_initial_weights(
    model_config: MistralCoconutConfig,
) -> list[tuple[str, np.ndarray]]:
    if not model_config.readout_adapter_enabled:
        return []
    adapter_rank = model_config.readout_adapter_rank
    if adapter_rank is not None and 0 < adapter_rank < model_config.n_embd:
        rng = np.random.default_rng(0)
        return [
            (
                "readout_adapter_down.weight",
                rng.normal(0.0, 0.02, size=(adapter_rank, model_config.n_embd)).astype(
                    np.float32
                ),
            ),
            (
                "readout_adapter_up.weight",
                np.zeros((model_config.n_embd, adapter_rank), dtype=np.float32),
            ),
        ]
    return [
        ("readout_adapter.weight", np.eye(model_config.n_embd, dtype=np.float32)),
    ]


@dataclass(frozen=True)
class _SafeTensorEntry:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


class _RawSafeTensorReader:
    def __init__(self, weight_path: Path):
        self.weight_path = weight_path
        with weight_path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        self._data_offset = 8 + header_len
        self._entries = {
            name: _SafeTensorEntry(
                dtype=str(spec["dtype"]),
                shape=tuple(int(dim) for dim in spec["shape"]),
                start=int(spec["data_offsets"][0]),
                end=int(spec["data_offsets"][1]),
            )
            for name, spec in header.items()
            if isinstance(spec, dict) and "data_offsets" in spec
        }

    def get_tensor(self, name: str) -> np.ndarray:
        entry = self._entries[name]
        count = math.prod(entry.shape)
        offset = self._data_offset + entry.start

        if entry.dtype == "BF16":
            raw = np.memmap(
                self.weight_path,
                mode="r",
                dtype=np.uint16,
                offset=offset,
                shape=(count,),
            )
            widened = raw.astype(np.uint32) << 16
            return widened.view(np.float32).reshape(entry.shape)

        if entry.dtype == "F32":
            dtype = np.float32
        elif entry.dtype == "F16":
            dtype = np.float16
        elif entry.dtype == "I64":
            dtype = np.int64
        else:
            raise TypeError(f"unsupported safetensors dtype {entry.dtype!r}")

        return np.memmap(
            self.weight_path,
            mode="r",
            dtype=dtype,
            offset=offset,
            shape=entry.shape,
        ).copy()


def _stream_load_dense_mistral_weights(
    *,
    model: MistralCoconutModel,
    weight_path: Path,
    model_config: MistralCoconutConfig,
    target_vocab_size: int,
    init_token_id: int,
) -> None:
    expected = set(tree_flatten(model.parameters(), destination={}).keys())
    loaded: set[str] = set()
    reader = _RawSafeTensorReader(weight_path)

    def load_dense(name: str, source_array: np.ndarray) -> None:
        array = mx.array(source_array)
        mx.eval(array)
        model.load_weights([(name, array)], strict=False)
        loaded.add(name)

    load_dense(
        "token_embedding.weight",
        _extend_vocab_rows(
            reader.get_tensor("tok_embeddings.weight"),
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        ),
    )
    for layer_index in range(model_config.n_layer):
        prefix = f"layers.{layer_index}"
        target_prefix = f"blocks.{layer_index}"
        for source_name, target_name in (
            ("attention.wq.weight", f"{target_prefix}.attention.wq.weight"),
            ("attention.wk.weight", f"{target_prefix}.attention.wk.weight"),
            ("attention.wv.weight", f"{target_prefix}.attention.wv.weight"),
            ("attention.wo.weight", f"{target_prefix}.attention.wo.weight"),
            ("attention_norm.weight", f"{target_prefix}.attention_norm.weight"),
            ("ffn_norm.weight", f"{target_prefix}.ffn_norm.weight"),
            ("feed_forward.w1.weight", f"{target_prefix}.feed_forward.w1.weight"),
            ("feed_forward.w2.weight", f"{target_prefix}.feed_forward.w2.weight"),
            ("feed_forward.w3.weight", f"{target_prefix}.feed_forward.w3.weight"),
        ):
            load_dense(target_name, reader.get_tensor(f"{prefix}.{source_name}"))
    load_dense("norm.weight", reader.get_tensor("norm.weight"))
    load_dense(
        "output.weight",
        _extend_vocab_rows(
            reader.get_tensor("output.weight"),
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        ),
    )
    load_dense("latent_proj.weight", np.eye(model_config.n_embd, dtype=np.float32))
    for name, value in _readout_adapter_initial_weights(model_config):
        load_dense(name, value)
    _ensure_all_expected_weights_loaded(expected=expected, loaded=loaded)


def _stream_load_quantized_mistral_weights(
    *,
    model: MistralCoconutModel,
    weight_path: Path,
    model_config: MistralCoconutConfig,
    target_vocab_size: int,
    init_token_id: int,
    bits: int,
    group_size: int,
    mode: str,
) -> None:
    expected = set(tree_flatten(model.parameters(), destination={}).keys())
    loaded: set[str] = set()
    reader = _RawSafeTensorReader(weight_path)

    def load_dense(name: str, source_array: np.ndarray) -> None:
        array = mx.array(source_array)
        mx.eval(array)
        model.load_weights([(name, array)], strict=False)
        loaded.add(name)

    def load_quantized(base_name: str, source_array: np.ndarray) -> None:
        quantized_parts = mx.quantize(
            mx.array(source_array),
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        mx.eval(*quantized_parts)
        param_names = [f"{base_name}.weight", f"{base_name}.scales"]
        if len(quantized_parts) > 2:
            param_names.append(f"{base_name}.biases")
        model.load_weights(
            list(zip(param_names, quantized_parts)),
            strict=False,
        )
        loaded.update(param_names)

    load_quantized(
        "token_embedding",
        _extend_vocab_rows(
            reader.get_tensor("tok_embeddings.weight"),
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        ),
    )
    for layer_index in range(model_config.n_layer):
        prefix = f"layers.{layer_index}"
        target_prefix = f"blocks.{layer_index}"
        for source_name, target_name in (
            ("attention.wq.weight", f"{target_prefix}.attention.wq"),
            ("attention.wk.weight", f"{target_prefix}.attention.wk"),
            ("attention.wv.weight", f"{target_prefix}.attention.wv"),
            ("attention.wo.weight", f"{target_prefix}.attention.wo"),
            ("feed_forward.w1.weight", f"{target_prefix}.feed_forward.w1"),
            ("feed_forward.w2.weight", f"{target_prefix}.feed_forward.w2"),
            ("feed_forward.w3.weight", f"{target_prefix}.feed_forward.w3"),
        ):
            load_quantized(target_name, reader.get_tensor(f"{prefix}.{source_name}"))
        load_dense(
            f"{target_prefix}.attention_norm.weight",
            reader.get_tensor(f"{prefix}.attention_norm.weight"),
        )
        load_dense(
            f"{target_prefix}.ffn_norm.weight",
            reader.get_tensor(f"{prefix}.ffn_norm.weight"),
        )
    load_dense("norm.weight", reader.get_tensor("norm.weight"))
    load_quantized(
        "output",
        _extend_vocab_rows(
            reader.get_tensor("output.weight"),
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        ),
    )
    load_dense("latent_proj.weight", np.eye(model_config.n_embd, dtype=np.float32))
    for name, value in _readout_adapter_initial_weights(model_config):
        load_dense(name, value)
    _ensure_all_expected_weights_loaded(expected=expected, loaded=loaded)


def _ensure_all_expected_weights_loaded(
    *,
    expected: set[str],
    loaded: set[str],
) -> None:
    missing = sorted(expected - loaded)
    if missing:
        raise ValueError(
            "failed to load all expected Mistral weights: " + ", ".join(missing)
        )


def _write_quantized_cache(
    *,
    cache_dir: Path,
    cache_weights_path: Path,
    model: MistralCoconutModel,
    source_model_id: str,
    source_revision: str | None,
    config_path: Path,
    params_path: Path,
    tokenizer_path: Path,
    bits: int,
    group_size: int,
    mode: str,
    target_vocab_size: int,
    init_token_id: int,
    readout_adapter_enabled: bool = False,
    readout_adapter_rank: int | None = None,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    mx.eval(model.parameters())
    model.save_weights(str(cache_weights_path))
    shutil.copy2(config_path, cache_dir / "config.json")
    shutil.copy2(params_path, cache_dir / "params.json")
    shutil.copy2(tokenizer_path, cache_dir / DEFAULT_MISTRAL_TOKENIZER_FILENAME)
    (cache_dir / "quantization.json").write_text(
        json.dumps(
            {
                "source_model_id": source_model_id,
                "source_revision": source_revision,
                "bits": bits,
                "group_size": group_size,
                "mode": mode,
                "target_vocab_size": target_vocab_size,
                "init_token_id": init_token_id,
                "readout_adapter_enabled": readout_adapter_enabled,
                "readout_adapter_rank": readout_adapter_rank or 0,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _extend_vocab_rows(
    source_rows: np.ndarray,
    *,
    target_vocab_size: int,
    init_token_id: int,
) -> np.ndarray:
    base_rows = np.asarray(source_rows)
    if target_vocab_size == base_rows.shape[0]:
        return base_rows
    if target_vocab_size < base_rows.shape[0]:
        raise ValueError("target_vocab_size must be >= source vocab size")
    if not 0 <= init_token_id < base_rows.shape[0]:
        raise ValueError("init_token_id must point inside the source vocabulary")

    extra_count = target_vocab_size - base_rows.shape[0]
    init_row = base_rows[init_token_id : init_token_id + 1]
    extra_rows = np.repeat(init_row, extra_count, axis=0)
    return np.concatenate([base_rows, extra_rows], axis=0)
