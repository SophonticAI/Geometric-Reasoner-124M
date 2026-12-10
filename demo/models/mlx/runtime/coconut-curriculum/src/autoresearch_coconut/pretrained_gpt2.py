"""GPT-2-compatible Coconut model family and pretrained weight loading."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .model import CoconutOutputs, LOSS_IGNORE_INDEX
from .tokenizer import CoconutTokenizer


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


def _gelu_new(x: mx.array) -> mx.array:
    coeff = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + mx.tanh(coeff * (x + 0.044715 * (x**3))))


class GPT2SelfAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError("dims must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dims // num_heads
        self.c_attn = nn.Linear(dims, 3 * dims, bias=True)
        self.c_proj = nn.Linear(dims, dims, bias=True)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        batch_size, seq_len, dims = x.shape
        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, dims)
        return self.c_proj(y)


class GPT2MLP(nn.Module):
    def __init__(self, dims: int):
        super().__init__()
        hidden_dims = 4 * dims
        self.c_fc = nn.Linear(dims, hidden_dims, bias=True)
        self.c_proj = nn.Linear(hidden_dims, dims, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.c_proj(_gelu_new(self.c_fc(x)))


class GPT2Block(nn.Module):
    def __init__(self, dims: int, num_heads: int, *, eps: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dims, eps=eps)
        self.attn = GPT2SelfAttention(dims, num_heads)
        self.ln_2 = nn.LayerNorm(dims, eps=eps)
        self.mlp = GPT2MLP(dims)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.attn(self.ln_1(x), mask)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass(frozen=True, slots=True)
class GPT2CoconutConfig:
    vocab_size: int
    max_seq_len: int
    n_layer: int
    n_head: int
    n_embd: int
    layer_norm_epsilon: float = 1e-5
    feedback_mode: str = "direct"
    readout_adapter_enabled: bool = False
    readout_adapter_rank: int | None = None


class GPT2CoconutModel(nn.Module):
    """GPT-2-compatible MLX Coconut model suitable for pretrained init."""

    def __init__(self, config: GPT2CoconutConfig, *, latent_token_id: int):
        super().__init__()
        self.config = config
        self.latent_token_id = latent_token_id
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.n_embd)
        self.blocks = [
            GPT2Block(
                config.n_embd,
                config.n_head,
                eps=config.layer_norm_epsilon,
            )
            for _ in range(config.n_layer)
        ]
        # Initialize projected feedback as identity so it starts close to direct feedback.
        self.latent_proj = nn.Linear(config.n_embd, config.n_embd, bias=True)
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
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

        # Untied lm_head: separate linear projection from hidden → vocab.
        # Initialized from the token_embedding weights (same as tied projection)
        # but can diverge under training. When trainable_module_suffixes
        # includes "lm_head", this trains independently of token_embedding.
        # When not explicitly trained, it stays equivalent to the tied projection.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Task-specific readout heads (Paper 6 experiment).
        # Set via attach_task_heads() — None by default, no effect on normal training.
        self._task_head_weights: mx.array | None = None  # [6, 2, n_embd]
        self._task_head_context: dict | None = None  # set before forward: {task_indices, answer_positions}

    def attach_task_heads(self, head_weights: dict[str, nn.Linear], task_order: list[str]):
        """Attach task-specific readout heads for Paper 6 experiment."""
        self._task_head_order = list(task_order)  # Store order for forward pass
        # Store heads as named attributes so they appear in parameters()
        for t in task_order:
            setattr(self, f"th_{t}", head_weights[t])

    def set_task_context(self, task_indices: mx.array, answer_positions: mx.array):
        """Set per-batch task context. Call before forward pass."""
        self._task_head_context = {"task_indices": task_indices, "answer_positions": answer_positions}

    def clear_task_context(self):
        self._task_head_context = None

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
        x = inputs_embeds
        for layer_index, block in enumerate(self.blocks, start=1):
            x = block(x, mask)
            if captured is not None and layer_index in capture_set and layer_index != len(self.blocks):
                captured[layer_index] = x
        hidden = self.ln_f(x)
        if self.readout_adapter is not None:
            hidden = self.readout_adapter(hidden)
        elif self.readout_adapter_down is not None and self.readout_adapter_up is not None:
            hidden = hidden + self.readout_adapter_up(self.readout_adapter_down(hidden))
        if captured is not None and len(self.blocks) in capture_set:
            captured[len(self.blocks)] = hidden
        logits = self.lm_head(hidden).astype(mx.float32)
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

        # Task-specific readout: compute task logits from hidden at answer positions.
        # Recompute head weights from actual parameters each forward pass (not the
        # stale _task_head_weights cache) so gradients flow to the th_* modules.
        task_logits = None
        ctx = self._task_head_context
        if ctx is not None and hasattr(self, "_task_head_order") and self._task_head_order:
            ti = ctx["task_indices"]       # [B]
            ap = ctx["answer_positions"]   # [B]
            B = hidden.shape[0]
            answer_hidden = hidden[mx.arange(B), ap]          # [B, n_embd]
            # Recompute from live parameters (not stale cache)
            live_weights = mx.stack([getattr(self, f"th_{t}").weight for t in self._task_head_order])
            selected_w = live_weights[ti]                      # [B, 2, n_embd]
            task_logits = (answer_hidden[:, None, :] * selected_w).sum(axis=-1)  # [B, 2]
            self._task_head_context = None  # consume context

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
            task_logits=task_logits,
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


def load_pretrained_gpt2_coconut_model(
    *,
    model_id: str,
    revision: str | None,
    tokenizer: CoconutTokenizer,
    max_seq_len: int,
    latent_token_id: int,
    extra_token_init_text: str = "<<",
    readout_adapter_enabled: bool = False,
    readout_adapter_rank: int | None = None,
) -> tuple[GPT2CoconutModel, dict[str, Any]]:
    """Build a GPT-2-compatible Coconut model and load HF safetensor weights."""

    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file as load_safetensors_file

    config_path = Path(
        hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            revision=revision,
        )
    )
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "gpt2":
        raise ValueError(
            f"pretrained_model_id {model_id!r} is not a GPT-2-family checkpoint"
        )

    weight_path = Path(
        hf_hub_download(
            repo_id=model_id,
            filename="model.safetensors",
            revision=revision,
        )
    )
    raw_weights = load_safetensors_file(str(weight_path))

    source_vocab_size = int(raw_config["vocab_size"])
    source_max_seq_len = int(raw_config["n_positions"])
    if max_seq_len > source_max_seq_len:
        raise ValueError(
            f"seq_len={max_seq_len} exceeds pretrained max positions {source_max_seq_len}"
        )
    if tokenizer.n_vocab < source_vocab_size:
        raise ValueError("target tokenizer vocab is smaller than the pretrained vocab")

    init_token_ids = tokenizer.encode_plain(extra_token_init_text)
    if len(init_token_ids) != 1:
        raise ValueError(
            "pretrained extra token init text must map to exactly one GPT-2 token"
        )
    init_token_id = init_token_ids[0]
    if init_token_id >= source_vocab_size:
        raise ValueError(
            "pretrained extra token init text must resolve to a base GPT-2 token id"
        )

    model_config = GPT2CoconutConfig(
        vocab_size=tokenizer.n_vocab,
        max_seq_len=max_seq_len,
        n_layer=int(raw_config["n_layer"]),
        n_head=int(raw_config["n_head"]),
        n_embd=int(raw_config["n_embd"]),
        layer_norm_epsilon=float(raw_config.get("layer_norm_epsilon", 1e-5)),
        readout_adapter_enabled=readout_adapter_enabled,
        readout_adapter_rank=readout_adapter_rank,
    )
    model = GPT2CoconutModel(model_config, latent_token_id=latent_token_id)
    model.load_weights(
        _gpt2_weight_pairs(
            model_config=model_config,
            source_weights=raw_weights,
            source_vocab_size=source_vocab_size,
            target_vocab_size=tokenizer.n_vocab,
            init_token_id=init_token_id,
        ),
        strict=True,
    )

    metadata = {
        "model_family": "gpt2",
        "pretrained_model_id": model_id,
        "pretrained_revision": revision,
        "pretrained_source_vocab_size": source_vocab_size,
        "pretrained_source_max_seq_len": source_max_seq_len,
        "pretrained_weight_path": str(weight_path),
        "pretrained_config_path": str(config_path),
        "pretrained_extra_token_init_text": extra_token_init_text,
        "pretrained_extra_token_init_id": init_token_id,
        "readout_adapter_rank": readout_adapter_rank,
    }
    return model, metadata


def _gpt2_weight_pairs(
    *,
    model_config: GPT2CoconutConfig,
    source_weights: dict[str, np.ndarray],
    source_vocab_size: int,
    target_vocab_size: int,
    init_token_id: int,
) -> list[tuple[str, mx.array]]:
    pairs: list[tuple[str, mx.array]] = []
    pairs.append(
        (
            "token_embedding.weight",
            mx.array(
                _extend_vocab_rows(
                    source_weights["wte.weight"],
                    target_vocab_size=target_vocab_size,
                    init_token_id=init_token_id,
                )
            ),
        )
    )
    pairs.append(
        (
            "position_embedding.weight",
            mx.array(
                source_weights["wpe.weight"][: model_config.max_seq_len].astype(np.float32)
            ),
        )
    )

    for layer_index in range(model_config.n_layer):
        prefix = f"h.{layer_index}"
        target_prefix = f"blocks.{layer_index}"
        pairs.extend(
            [
                (
                    f"{target_prefix}.ln_1.weight",
                    mx.array(source_weights[f"{prefix}.ln_1.weight"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.ln_1.bias",
                    mx.array(source_weights[f"{prefix}.ln_1.bias"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.attn.c_attn.weight",
                    mx.array(source_weights[f"{prefix}.attn.c_attn.weight"].T.astype(np.float32)),
                ),
                (
                    f"{target_prefix}.attn.c_attn.bias",
                    mx.array(source_weights[f"{prefix}.attn.c_attn.bias"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.attn.c_proj.weight",
                    mx.array(source_weights[f"{prefix}.attn.c_proj.weight"].T.astype(np.float32)),
                ),
                (
                    f"{target_prefix}.attn.c_proj.bias",
                    mx.array(source_weights[f"{prefix}.attn.c_proj.bias"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.ln_2.weight",
                    mx.array(source_weights[f"{prefix}.ln_2.weight"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.ln_2.bias",
                    mx.array(source_weights[f"{prefix}.ln_2.bias"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.mlp.c_fc.weight",
                    mx.array(source_weights[f"{prefix}.mlp.c_fc.weight"].T.astype(np.float32)),
                ),
                (
                    f"{target_prefix}.mlp.c_fc.bias",
                    mx.array(source_weights[f"{prefix}.mlp.c_fc.bias"].astype(np.float32)),
                ),
                (
                    f"{target_prefix}.mlp.c_proj.weight",
                    mx.array(source_weights[f"{prefix}.mlp.c_proj.weight"].T.astype(np.float32)),
                ),
                (
                    f"{target_prefix}.mlp.c_proj.bias",
                    mx.array(source_weights[f"{prefix}.mlp.c_proj.bias"].astype(np.float32)),
                ),
            ]
        )

    pairs.extend(
        [
            ("ln_f.weight", mx.array(source_weights["ln_f.weight"].astype(np.float32))),
            ("ln_f.bias", mx.array(source_weights["ln_f.bias"].astype(np.float32))),
            (
                "latent_proj.weight",
                mx.eye(model_config.n_embd, dtype=mx.float32),
            ),
            (
                "latent_proj.bias",
                mx.zeros((model_config.n_embd,), dtype=mx.float32),
            ),
        ]
    )
    # Untied lm_head: initialize from token_embedding weight (transposed to
    # match nn.Linear convention). This starts equivalent to the old tied
    # projection (matmul with embedding.T) but can diverge under training
    # when trainable_module_suffixes includes "lm_head".
    token_emb_weight = _extend_vocab_rows(
        source_weights["wte.weight"],
        target_vocab_size=target_vocab_size,
        init_token_id=init_token_id,
    )
    pairs.append(
        (
            "lm_head.weight",
            mx.array(token_emb_weight.astype(np.float32)),
        )
    )

    if model_config.readout_adapter_enabled:
        adapter_rank = model_config.readout_adapter_rank
        if adapter_rank is not None and 0 < adapter_rank < model_config.n_embd:
            rng = np.random.default_rng(0)
            pairs.extend(
                [
                    (
                        "readout_adapter_down.weight",
                        mx.array(
                            rng.normal(
                                0.0,
                                0.02,
                                size=(adapter_rank, model_config.n_embd),
                            ).astype(np.float32)
                        ),
                    ),
                    (
                        "readout_adapter_up.weight",
                        mx.zeros((model_config.n_embd, adapter_rank), dtype=mx.float32),
                    ),
                ]
            )
        else:
            pairs.append(
                (
                    "readout_adapter.weight",
                    mx.eye(model_config.n_embd, dtype=mx.float32),
                )
            )
    return pairs


def _extend_vocab_rows(
    source_rows: np.ndarray,
    *,
    target_vocab_size: int,
    init_token_id: int,
) -> np.ndarray:
    base_rows = source_rows.astype(np.float32)
    if target_vocab_size == base_rows.shape[0]:
        return base_rows
    if target_vocab_size < base_rows.shape[0]:
        raise ValueError("target vocab size must be >= source vocab size")
    extra_count = target_vocab_size - base_rows.shape[0]
    extra_rows = np.repeat(base_rows[init_token_id : init_token_id + 1], extra_count, axis=0)
    return np.concatenate([base_rows, extra_rows], axis=0)


__all__ = [
    "GPT2CoconutConfig",
    "GPT2CoconutModel",
    "load_pretrained_gpt2_coconut_model",
]
