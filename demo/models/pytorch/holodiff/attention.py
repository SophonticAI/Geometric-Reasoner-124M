"""Attention mask construction for diffusion training/inference.

PyTorch port of `diffusion_attention.build_diffusion_attention_mask`. Produces
an additive mask of shape `(1, 1, seq_len, seq_len)` with `0.0` for allowed
positions and `-inf` for blocked positions — the convention
`F.scaled_dot_product_attention` accepts via `attn_mask`.
"""

from __future__ import annotations

import torch


def build_diffusion_attention_mask(
    seq_len: int,
    mode: str = "bidirectional",
    anneal_ratio: float = 1.0,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build attention mask for diffusion training/inference.

    Args:
        seq_len: Sequence length.
        mode: One of "causal", "bidirectional", "annealed".
        anneal_ratio: For "annealed" mode, fraction of future positions to
            reveal. 0.0 = fully causal, 1.0 = fully bidirectional.
        device: Device for the mask tensor.
        dtype: Dtype (typically float32 to keep -inf representable).
        generator: Optional torch.Generator for reproducible "annealed" sampling.

    Returns:
        Additive mask of shape (1, 1, seq_len, seq_len). 0.0 = allowed,
        -inf = blocked. Matches the MLX implementation's convention exactly.
    """
    if mode == "bidirectional":
        return torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)

    positions = torch.arange(seq_len, device=device)
    causal = positions[None, :] > positions[:, None]  # True = future-of-i = blocked

    if mode == "causal":
        blocked = causal
    elif mode == "annealed":
        reveal = torch.rand((seq_len, seq_len), device=device, generator=generator) < anneal_ratio
        blocked = causal & ~reveal
    else:
        raise ValueError(f"Unknown attention mask mode: {mode!r}")

    out = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    out = out.masked_fill(blocked, float("-inf"))
    return out.view(1, 1, seq_len, seq_len)


__all__ = ["build_diffusion_attention_mask"]
