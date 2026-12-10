"""Sequence construction, mask-token resizing, and diffusion masking.

PyTorch port of the data-shaping helpers from `train_paper5_phase1` and
`train_paper5_phase3`:

  - `resize_for_mask_token`: extend embedding + lm_head by one row so the
    [MASK] token sits at index `tokenizer.n_vocab`. Called once after model
    load, before training.
  - `apply_diffusion_mask`: random masking with `src_mask` protection. Used
    in Variant C to mask question tokens once per training example.
  - `build_phase3_training_sequence` / `build_phase3_inference_sequence`:
    sequence layout with `N_LATENT` continuous latent positions.

Constants (matched to MLX `train_paper5_phase1` / `train_paper5_phase3`):
  TRUE_TOKEN = 17821, FALSE_TOKEN = 25101  (GPT-2 token IDs)
  PRETRAINED_MODEL_ID = "openai-community/gpt2"
  MAX_SEQ_LEN = 384
  N_LATENT = 4
  NUM_DENOISE_STEPS = 16
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .gpt2 import GPT2CoconutModel

TRUE_TOKEN = 17821
FALSE_TOKEN = 25101
LOSS_IGNORE_INDEX = -100
PRETRAINED_MODEL_ID = "openai-community/gpt2"
PRETRAINED_REVISION: str | None = None
MAX_SEQ_LEN = 384
NUM_DENOISE_STEPS = 16
N_LATENT = 4


# ---------------------------------------------------------------------------
# Mask token vocab extension
# ---------------------------------------------------------------------------
def resize_for_mask_token(model: GPT2CoconutModel, mask_token_id: int) -> None:
    """Extend `token_embedding` and `lm_head` by one row for the [MASK] token.

    The new row is initialised to zeros (matching the MLX original). The
    embedding sits at index `mask_token_id` (which equals the old vocab size
    when called immediately after model load).
    """
    current_vocab = model.token_embedding.weight.shape[0]
    target_vocab = mask_token_id + 1
    if current_vocab >= target_vocab:
        return
    n_new = target_vocab - current_vocab
    n_embd = model.token_embedding.weight.shape[1]
    device = model.token_embedding.weight.device
    dtype = model.token_embedding.weight.dtype

    # token_embedding
    old_emb = model.token_embedding.weight.detach()
    new_emb = torch.cat([old_emb, torch.zeros(n_new, n_embd, dtype=dtype, device=device)], dim=0)
    new_token_embedding = nn.Embedding(target_vocab, n_embd, device=device, dtype=dtype)
    with torch.no_grad():
        new_token_embedding.weight.copy_(new_emb)
    model.token_embedding = new_token_embedding

    # lm_head — same expansion
    old_lm = model.lm_head.weight.detach()
    new_lm = torch.cat([old_lm, torch.zeros(n_new, n_embd, dtype=dtype, device=device)], dim=0)
    new_lm_head = nn.Linear(n_embd, target_vocab, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        new_lm_head.weight.copy_(new_lm)
    model.lm_head = new_lm_head


# ---------------------------------------------------------------------------
# Diffusion masking (random token-level corruption)
# ---------------------------------------------------------------------------
def apply_diffusion_mask(
    input_ids: torch.Tensor,
    mask_token_id: int,
    noise_level: torch.Tensor,
    src_mask: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly replace tokens with [MASK], respecting protected positions.

    Args:
        input_ids: (B, N) int tensor of token IDs.
        mask_token_id: integer token ID of the [MASK] token.
        noise_level: (B,) float tensor in (0, 1] giving per-example mask rate.
        src_mask: (B, N) bool tensor; True = NEVER mask this position.
        generator: optional torch.Generator for deterministic masking.

    Returns:
        (noised_ids, loss_mask):
          noised_ids — (B, N) with masked positions replaced by mask_token_id
          loss_mask  — (B, N) bool, True iff position was masked (these are
                       the positions LM-CE supervises)
    """
    B, N = input_ids.shape
    device = input_ids.device
    mask_probs = noise_level.unsqueeze(-1).expand(B, N)
    rand = torch.rand((B, N), device=device, generator=generator)
    should_mask = rand < mask_probs
    should_mask = should_mask & ~src_mask
    noised = torch.where(
        should_mask,
        torch.tensor(mask_token_id, dtype=input_ids.dtype, device=device),
        input_ids,
    )
    return noised, should_mask


# ---------------------------------------------------------------------------
# Sequence construction (Variant C / Phase 3 layout)
# ---------------------------------------------------------------------------
def build_phase3_training_sequence(
    tok: Any, example: dict, mask_token_id: int
) -> dict:
    """Build the training sequence: [question] [latent×N_LATENT] [###] [ ] [MASK].

    Latent positions hold a placeholder token ID (`tok.latent_token_id`) — the
    embeddings at those positions are overwritten with continuous values at
    runtime (see `chain_forward`).
    """
    q_tokens = tok.encode_question(example["question"])
    latent_placeholder = [tok.latent_token_id] * N_LATENT
    prefix = tok.encode_plain("### ")
    answer_tokens = tok.encode_plain(example["answer"])
    if len(answer_tokens) != 1:
        raise ValueError(
            f"answer {example['answer']!r} tokenised to {len(answer_tokens)} tokens"
        )

    input_ids = q_tokens + latent_placeholder + prefix + [mask_token_id]
    latent_start = len(q_tokens)
    latent_positions = list(range(latent_start, latent_start + N_LATENT))

    return {
        "input_ids": input_ids,
        "q_len": len(q_tokens),
        "latent_positions": latent_positions,
        "label": 1 if example["answer"] == "True" else 0,
    }


def build_phase3_inference_sequence(
    tok: Any, question: str, mask_token_id: int
) -> tuple[list[int], int, list[int]]:
    """Build inference sequence: [question] [latent×N_LATENT] [MASK]×3.

    The post-question region (###, space, answer) is fully masked at inference;
    only the latent positions and the question carry information.
    """
    q_tokens = tok.encode_question(question)
    latent_placeholder = [tok.latent_token_id] * N_LATENT
    prefix_and_answer = [mask_token_id] * 3  # ###, space, answer — all masked
    input_ids = q_tokens + latent_placeholder + prefix_and_answer

    latent_start = len(q_tokens)
    latent_positions = list(range(latent_start, latent_start + N_LATENT))
    return input_ids, len(q_tokens), latent_positions


__all__ = [
    "TRUE_TOKEN", "FALSE_TOKEN", "LOSS_IGNORE_INDEX",
    "PRETRAINED_MODEL_ID", "PRETRAINED_REVISION", "MAX_SEQ_LEN",
    "NUM_DENOISE_STEPS", "N_LATENT",
    "resize_for_mask_token",
    "apply_diffusion_mask",
    "build_phase3_training_sequence",
    "build_phase3_inference_sequence",
]
