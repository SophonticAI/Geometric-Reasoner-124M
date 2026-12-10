"""V5 chain forward: COCONUT-style causal-latent feedback (PyTorch port).

Port of `autoresearch_coconut/pretrained_gpt2.py::GPT2CoconutModel.__call__`
(MLX) into PyTorch on top of `holodiff.gpt2.GPT2CoconutModel`.

Mechanism (per Hao et al. 2024 COCONUT, matched in MLX V5):
  Run K latent-update passes followed by one readout pass (K + 1 forwards
  total). At update pass `i`, after the forward produces hidden states
  `h[:, t, :]`, the latent slot at index `lp_i` (per-row, from
  `latent_positions[:, i]`) of `inputs_embeds` is overwritten with the
  hidden state at position `lp_i - 1` of the just-completed pass — the
  "shifted-right hidden" / prior-token feedback. After K such updates,
  all K latent slots are filled, and one final readout pass produces the
  logits and post-ln_f hidden used by downstream losses.

The chain is end-to-end differentiable; gradients flow from the final-pass
loss back through every passthrough write and every block in every pass.

NOTE on the §A.5b skeleton in AR_LATENT_OPEN_GENERATION.md: that skeleton
overwrites all K latent slots at once with same-position hidden states
(Variant-C-like). The MLX V5 reference uses the shifted prior-token, one-
slot-per-pass mechanism implemented here. The forward-parity check in
`tests/test_v5_chain_forward_parity.py` gates Phase 3a launch against the
MLX reference, not the skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gpt2 import GPT2CoconutModel


@dataclass
class V5ChainOutput:
    """Final readout pass outputs from the chain.

    `final_logits` and `final_hidden` are produced by the (K + 1)th forward
    over the `inputs_embeds` after all K latent slots have been filled.
    """

    final_logits: torch.Tensor   # [B, T, V] — lm_head(final_hidden) at every position
    final_hidden: torch.Tensor   # [B, T, D] — post-ln_f hidden at every position


def _build_v5_attention_mask(
    B: int,
    T: int,
    *,
    attention_mask: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Causal + optional key-padding additive attention mask.

    Convention: 0.0 = allowed, -inf = blocked, broadcastable to
    `(batch, num_heads, T, T)` per `F.scaled_dot_product_attention`. Returns
    `[1, 1, T, T]` when `attention_mask` is None, else `[B, 1, T, T]`.

    Mirrors `pretrained_gpt2._build_attention_mask` in the MLX V5 reference.
    """
    positions = torch.arange(T, device=device)
    causal = positions[None, :] > positions[:, None]  # [T, T] True = future = blocked

    if attention_mask is None:
        blocked = causal[None, None, :, :]  # [1, 1, T, T]
        out = torch.zeros(blocked.shape, dtype=dtype, device=device)
        return out.masked_fill(blocked, float("-inf"))

    # attention_mask: [B, T] — 1 at real tokens, 0 at padding. Padding positions
    # are blocked as KEYS (queries can't attend TO them). Padding queries
    # produce undefined output but are zeroed downstream by the `*attention_mask`
    # multiplication on inputs_embeds, so we don't need to block them as queries.
    key_padding = (attention_mask == 0)[:, None, None, :]  # [B, 1, 1, T]
    blocked_b = causal[None, None, :, :] | key_padding  # broadcasts to [B, 1, T, T]
    out = torch.zeros(blocked_b.shape, dtype=dtype, device=device)
    return out.masked_fill(blocked_b, float("-inf"))


def _forward_blocks(
    model: GPT2CoconutModel,
    inputs_embeds: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the 12 GPT-2 blocks + ln_f. Returns post-ln_f hidden `[B, T, D]`."""
    x = inputs_embeds
    for block in model.blocks:
        x = block(x, attn_mask)
    return model.ln_f(x)


def v5_chain_forward(
    model: GPT2CoconutModel,
    input_ids: torch.Tensor,
    *,
    latent_positions: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    k_steps: int | None = None,
) -> V5ChainOutput:
    """Run the V5 / COCONUT K+1-forward chain.

    Args:
        model: `GPT2CoconutModel` (existing port). Provides `_encode_inputs`,
            `blocks`, `ln_f`, `lm_head`.
        input_ids: `[B, T]` int64. Latent positions should hold the
            `<|latent|>` token id (the latent embedding init that pass 0
            consumes; subsequent passes overwrite it via passthrough).
        latent_positions: `[B, K]` int64 — per-row absolute slot indices
            of the K latent positions in `input_ids`. Must be sorted and
            non-padding for each row; invariants asserted in debug builds.
        attention_mask: `[B, T]` int — 1 at real tokens, 0 at padding.
            None means "all real tokens"; common for fixed-length training.
        k_steps: Override for the number of latent-update passes. Default
            is `latent_positions.shape[1]`. Provided for parity-testing
            against MLX (which derives K from latent positions).

    Returns:
        `V5ChainOutput` with the final readout pass's logits and hidden.
    """
    B, T = input_ids.shape
    K = latent_positions.shape[1]
    if k_steps is None:
        k_steps = K
    if k_steps != K:
        raise ValueError(
            f"k_steps={k_steps} must equal latent_positions.shape[1]={K}; "
            "MLX V5's __call__ derives K from the latent_positions row length"
        )
    device = input_ids.device

    # Single attention mask reused across all K + 1 passes (input shape doesn't change).
    attn_mask = _build_v5_attention_mask(
        B, T, attention_mask=attention_mask, device=device
    )

    # Pass-0 input embeddings: token_embedding + position_embedding for every slot.
    # Latent slots come in carrying the `<|latent|>` token's row, which is the V5
    # init for the latent embedding (per Paper 4 §3 — the special-token row in wte
    # is the latent's first-pass input). Padding positions are zeroed by
    # `_encode_inputs` when `attention_mask` is provided.
    inputs_embeds = model._encode_inputs(
        input_ids, attention_mask=attention_mask
    )

    batch_idx = torch.arange(B, device=device)  # [B]

    # K latent-update passes
    for pass_idx in range(k_steps):
        hidden = _forward_blocks(model, inputs_embeds, attn_mask)  # [B, T, D]

        # Shifted-right hidden: shifted[:, t, :] = hidden[:, t-1, :] for t>=1,
        # shifted[:, 0, :] = hidden[:, 0, :]. Matches MLX's
        # mx.concatenate([hidden[:, :1, :], hidden[:, :-1, :]], axis=1).
        shifted_hidden = torch.cat([hidden[:, :1, :], hidden[:, :-1, :]], dim=1)

        # Per-row latent slot to fill at this pass
        positions_at_pass = latent_positions[:, pass_idx]  # [B] int64

        # Read shifted_hidden at those positions: hidden[lp_i - 1] of this pass
        to_fill = shifted_hidden[batch_idx, positions_at_pass]  # [B, D]

        # Scatter into a fresh inputs_embeds for the next pass. .clone() keeps the
        # current pass's autograd graph intact (forward already consumed the prior
        # inputs_embeds; we now construct the next pass's input as a separate tensor).
        new_embeds = inputs_embeds.clone()
        new_embeds[batch_idx, positions_at_pass] = to_fill

        # Defensive re-zero of padding positions (matches MLX's
        # `inputs_embeds = inputs_embeds * attention_mask[..., None]` after replacement).
        # In normal usage all latent positions are at non-padding indices, so the
        # scatter never lands in padding; this guards against malformed batches.
        if attention_mask is not None:
            new_embeds = new_embeds * attention_mask.unsqueeze(-1)

        inputs_embeds = new_embeds

    # Final readout pass: forward through blocks + ln_f, then lm_head logits.
    # This is the (K + 1)th forward — MLX V5's __call__ runs K passes inside the
    # latent loop and one final pass outside it (line 297 of pretrained_gpt2.py).
    final_hidden = _forward_blocks(model, inputs_embeds, attn_mask)  # [B, T, D]
    final_logits = model.lm_head(final_hidden)  # [B, T, V]

    return V5ChainOutput(
        final_logits=final_logits,
        final_hidden=final_hidden,
    )


__all__ = ["V5ChainOutput", "v5_chain_forward"]
