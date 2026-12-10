"""GPT-2 124M backbone with COCONUT-compatible interface.

PyTorch port of `autoresearch_coconut.pretrained_gpt2.GPT2CoconutModel`,
trimmed to the surface Variant C actually uses: `_encode_inputs`, `blocks`,
`ln_f`, `lm_head`, `token_embedding`, `position_embedding`. The `latent_proj`,
`readout_adapter`, `attach_task_heads`, `measure_feedback_telemetry`, and
`generate` paths from the MLX original are not used by Variant C and are
omitted here. They can be added back if a future experiment needs them.

The MLX architecture is preserved exactly so HuggingFace GPT-2 weights load
cleanly. Specifically:
  - `c_attn` / `c_proj` / `c_fc` are `nn.Linear` (not Conv1D), and the HF
    weight transposes happen in `_gpt2_weight_pairs`.
  - `_gelu_new` is the tanh approximation that matches GPT-2's pretraining
    activation (HF calls it `gelu_new` / `gelu_tanh`).
  - The attention is bidirectional/causal-by-mask; the mask is supplied
    externally so callers can control regime (causal vs bidirectional vs
    annealed) per `diffusion_attention.build_diffusion_attention_mask`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Explicit math-kernel SDPA context manager — guarantees both forward AND
# backward use the plain matmul+softmax kernel, not flash/mem-efficient.
# The global `torch.backends.cuda.enable_*_sdp` flags affect kernel
# *availability*, but PyTorch's autograd may still pick a flash/mem-efficient
# backward for a forward that ran on math (forward kernel selection is
# independent of backward kernel selection in some PyTorch versions). The
# explicit `sdpa_kernel` context manager guarantees both paths, which is
# what's needed to match MLX's reference attention numerics on the multi-task
# gradient interference path. See team-lead audit 2026-04-27.
import os as _os

# Honor the HOLODIFF_ALLOW_FLASH_SDPA env var: if set to "1", skip the explicit
# math-kernel wrap and let PyTorch's default backend dispatcher run. This lets
# us A/B test "prior regime (default SDPA)" vs "current fix (math SDPA)" by
# launching with HOLODIFF_ALLOW_FLASH_SDPA=1.
_FORCE_MATH_SDPA = _os.environ.get("HOLODIFF_ALLOW_FLASH_SDPA", "0") != "1"
try:
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel
    from torch.nn.attention import SDPBackend as _SDPBackend
    _SDPA_MATH_BACKEND = [_SDPBackend.MATH]
    _HAS_SDPA_KERNEL = _FORCE_MATH_SDPA
except ImportError:  # pragma: no cover
    _HAS_SDPA_KERNEL = False


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    """Tanh-approximation GELU, matching GPT-2 pretraining (`gelu_new`)."""
    coeff = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + torch.tanh(coeff * (x + 0.044715 * x.pow(3))))


class GPT2SelfAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError("dims must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dims // num_heads
        self.c_attn = nn.Linear(dims, 3 * dims, bias=True)
        self.c_proj = nn.Linear(dims, dims, bias=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        batch_size, seq_len, dims = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        # F.scaled_dot_product_attention accepts an additive attn_mask of shape
        # (..., L_q, L_k) with 0.0 for allowed and -inf for blocked, broadcasting
        # over batch and head dims. This matches the convention used by both
        # `_build_attention_mask` (causal) and `build_diffusion_attention_mask`.
        # Wrap in explicit `sdpa_kernel([MATH])` to guarantee math kernel for
        # BOTH forward and backward (global flags may not cover backward).
        if _HAS_SDPA_KERNEL:
            with _sdpa_kernel(_SDPA_MATH_BACKEND):
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, dims)
        return self.c_proj(y)


class GPT2MLP(nn.Module):
    def __init__(self, dims: int):
        super().__init__()
        hidden_dims = 4 * dims
        self.c_fc = nn.Linear(dims, hidden_dims, bias=True)
        self.c_proj = nn.Linear(hidden_dims, dims, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(_gelu_new(self.c_fc(x)))


class GPT2Block(nn.Module):
    def __init__(self, dims: int, num_heads: int, *, eps: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dims, eps=eps)
        self.attn = GPT2SelfAttention(dims, num_heads)
        self.ln_2 = nn.LayerNorm(dims, eps=eps)
        self.mlp = GPT2MLP(dims)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), mask)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass(frozen=True)
class GPT2CoconutConfig:
    vocab_size: int
    max_seq_len: int
    n_layer: int
    n_head: int
    n_embd: int
    layer_norm_epsilon: float = 1e-5


class GPT2CoconutModel(nn.Module):
    """GPT-2 124M with the surface Variant C needs.

    Differences from the MLX original (intentional trimming, see module docstring):
      - No `latent_proj`, `readout_adapter`, `attach_task_heads`,
        `measure_feedback_telemetry`, `generate`.
      - The `__call__` of the MLX version implements COCONUT-style latent
        feedback. Variant C does its own multi-step chain via
        `holodiff.variant_c.chain_forward`, so this class exposes the
        primitives (`_encode_inputs`, `blocks`, `ln_f`, `lm_head`) that
        `chain_forward` composes.
    """

    def __init__(self, config: GPT2CoconutConfig, *, latent_token_id: int):
        super().__init__()
        self.config = config
        self.latent_token_id = latent_token_id
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.n_embd)
        self.blocks = nn.ModuleList(
            [
                GPT2Block(config.n_embd, config.n_head, eps=config.layer_norm_epsilon)
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        # Untied lm_head, initialised from token_embedding rows. Trains
        # independently when its parameters are included in the optimizer.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def _encode_inputs(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if position_ids is None:
            seq_len = input_ids.shape[1]
            position_ids = torch.arange(
                seq_len, dtype=torch.long, device=input_ids.device
            ).unsqueeze(0).expand_as(input_ids)
        embeddings = self.token_embedding(input_ids) + self.position_embedding(position_ids)
        if attention_mask is not None:
            embeddings = embeddings * attention_mask.unsqueeze(-1)
        return embeddings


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


def _gpt2_state_dict(
    *,
    model_config: GPT2CoconutConfig,
    source_weights: dict[str, np.ndarray],
    source_vocab_size: int,
    target_vocab_size: int,
    init_token_id: int,
) -> dict[str, torch.Tensor]:
    """Translate HF safetensor keys to GPT2CoconutModel parameter names.

    HF stores attention/MLP projections in the `Conv1D` shape `(in, out)`,
    which is the transpose of `nn.Linear`'s `(out, in)` parameter shape. The
    `.T` calls below restore the right orientation.
    """
    sd: dict[str, torch.Tensor] = {}

    # Token embedding (extended for any extra special tokens).
    sd["token_embedding.weight"] = torch.from_numpy(
        _extend_vocab_rows(
            source_weights["wte.weight"],
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        )
    )
    sd["position_embedding.weight"] = torch.from_numpy(
        source_weights["wpe.weight"][: model_config.max_seq_len].astype(np.float32)
    )

    for layer_index in range(model_config.n_layer):
        prefix = f"h.{layer_index}"
        target_prefix = f"blocks.{layer_index}"
        sd[f"{target_prefix}.ln_1.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.ln_1.weight"].astype(np.float32)
        )
        sd[f"{target_prefix}.ln_1.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.ln_1.bias"].astype(np.float32)
        )
        sd[f"{target_prefix}.attn.c_attn.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.attn.c_attn.weight"].T.astype(np.float32)
        )
        sd[f"{target_prefix}.attn.c_attn.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.attn.c_attn.bias"].astype(np.float32)
        )
        sd[f"{target_prefix}.attn.c_proj.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.attn.c_proj.weight"].T.astype(np.float32)
        )
        sd[f"{target_prefix}.attn.c_proj.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.attn.c_proj.bias"].astype(np.float32)
        )
        sd[f"{target_prefix}.ln_2.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.ln_2.weight"].astype(np.float32)
        )
        sd[f"{target_prefix}.ln_2.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.ln_2.bias"].astype(np.float32)
        )
        sd[f"{target_prefix}.mlp.c_fc.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.mlp.c_fc.weight"].T.astype(np.float32)
        )
        sd[f"{target_prefix}.mlp.c_fc.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.mlp.c_fc.bias"].astype(np.float32)
        )
        sd[f"{target_prefix}.mlp.c_proj.weight"] = torch.from_numpy(
            source_weights[f"{prefix}.mlp.c_proj.weight"].T.astype(np.float32)
        )
        sd[f"{target_prefix}.mlp.c_proj.bias"] = torch.from_numpy(
            source_weights[f"{prefix}.mlp.c_proj.bias"].astype(np.float32)
        )

    sd["ln_f.weight"] = torch.from_numpy(source_weights["ln_f.weight"].astype(np.float32))
    sd["ln_f.bias"] = torch.from_numpy(source_weights["ln_f.bias"].astype(np.float32))

    # Untied lm_head: initialise from the (extended) token embedding rows.
    # nn.Linear(in, out) parameter is shape (out, in); token_embedding row is
    # already (vocab, n_embd) which equals (out, in) for an out=vocab linear.
    sd["lm_head.weight"] = torch.from_numpy(
        _extend_vocab_rows(
            source_weights["wte.weight"],
            target_vocab_size=target_vocab_size,
            init_token_id=init_token_id,
        ).astype(np.float32)
    )

    return sd


def load_pretrained_gpt2_coconut_model(
    *,
    model_id: str,
    revision: str | None,
    tokenizer: Any,
    max_seq_len: int,
    latent_token_id: int,
    extra_token_init_text: str = "<<",
) -> tuple[GPT2CoconutModel, dict[str, Any]]:
    """Build a GPT-2 124M-compatible model and load HF safetensor weights.

    `tokenizer` is duck-typed: it must expose `n_vocab` (int) and
    `encode_plain(text) -> list[int]`.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file as load_safetensors_file

    config_path = Path(
        hf_hub_download(repo_id=model_id, filename="config.json", revision=revision)
    )
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "gpt2":
        raise ValueError(
            f"pretrained_model_id {model_id!r} is not a GPT-2-family checkpoint"
        )

    weight_path = Path(
        hf_hub_download(repo_id=model_id, filename="model.safetensors", revision=revision)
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
    )
    model = GPT2CoconutModel(model_config, latent_token_id=latent_token_id)
    state_dict = _gpt2_state_dict(
        model_config=model_config,
        source_weights=raw_weights,
        source_vocab_size=source_vocab_size,
        target_vocab_size=tokenizer.n_vocab,
        init_token_id=init_token_id,
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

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
    }
    return model, metadata


__all__ = [
    "GPT2CoconutConfig",
    "GPT2CoconutModel",
    "load_pretrained_gpt2_coconut_model",
]
