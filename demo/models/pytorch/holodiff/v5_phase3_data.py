"""V5 Phase 3 data builder: V5 layout extended with a response tail.

Per AR_LATENT_OPEN_GENERATION.md §2.1, the Phase 3 sequence is:

    [ question_tokens (incl trailing \\n) ]
    [ start_latent_token ]
    [ latent_token × K=4 ]
    [ end_latent_token ]
    [ "###" (21017) ]
    [ " " single-space (220) ]
    [ "True" or "False" (17821 / 25101) ]    ← V5 / Phase 3a layout ends here
    [ response_tokens ]                       ← NEW for Phase 3
    [ eos_token ]

Inference (perturbation eval): drop the True/False, response, and eos. The
chain runs over the question + latents + "###" + " " prefix, and the lm_head
samples True/False at the answer slot, then continues sampling response tokens.

Positions of interest in the training layout (T = q_len + 10 + n_response):
  - latent_positions = [q_len+1, q_len+2, q_len+3, q_len+4]
  - "###" pos        = q_len + 6
  - SPACE pos        = q_len + 7   ← `answer_position` for the MLP
  - True/False pos   = q_len + 8
  - response_start   = q_len + 9
  - eos pos          = T - 1

Loss masks (shifted-coord `[B, T-1]`):
  - lm_question_mask: 1 at positions 0..q_len+7 (predicting q+start+latents+end+
    "###"+" "+True/False) EXCEPT position q_len+6 (predicting " " from
    h["###"], the §3.2 skip). The True/False prediction at q_len+7 IS
    supervised — that's the lm_head reversal signal Paper 4 §4b.1 documents.
  - lm_response_mask: 1 at positions q_len+8..T-2 (predicting response tokens
    + eos from h[True/False] and h[response_<t]).
  - Both masks are 0 at padding positions.

The split between the two masks is at position q_len+7 / q_len+8 — the
boundary between "what V5 already supervised" (lm_question) and "what Phase 3
adds" (lm_response).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data import N_LATENT
from .paired_llm_data import normalised_response
from .tokenizer import CoconutTokenizer
from .v5_replication_data import (
    _HASH_TOKEN_ID,
    _SPACE_TOKEN_ID,
    _TRUE_TOKEN_ID,
    _FALSE_TOKEN_ID,
)


def encode_v5_phase3_sequence(
    tok: CoconutTokenizer,
    question: str,
    answer: str | None,
    response_text: str | None,
    *,
    max_total_len: int,
    max_response_tokens: int = 80,
) -> tuple[list[int], list[int], int, int, int]:
    """Build a Phase 3 input_ids sequence for one example.

    Returns ``(input_ids, latent_positions, answer_position, response_start, seq_len)``:
      - input_ids: full sequence (no padding)
      - latent_positions: K=4 absolute slot indices
      - answer_position: SPACE position (where MLP reads, same as Phase 3a)
      - response_start: position of the FIRST response token (i.e., q_len+9 if
        full training layout). For inference (response_text=None) this is one
        past the SPACE position — the slot where True/False would be sampled.
      - seq_len: len(input_ids) before padding

    `answer` and `response_text` may both be None for inference encodings (no
    True/False, no response, no eos appended).
    """
    q_tokens = tok.encode_question(question)
    if answer is not None and answer not in ("True", "False"):
        raise ValueError(f"answer must be 'True'/'False'/None, got {answer!r}")

    has_answer = answer is not None
    has_response = response_text is not None
    if has_response and not has_answer:
        raise ValueError("response_text requires answer; cannot have response without answer")

    response_tokens: list[int] = []
    if has_response:
        response_tokens = tok.encode_plain(response_text)
        if max_response_tokens > 0 and len(response_tokens) > max_response_tokens:
            response_tokens = response_tokens[:max_response_tokens]

    # Fixed overhead: start_latent + 4 latents + end_latent + "###" + " "
    # + (True/False if training) + response + eos (if response present)
    overhead = 1 + N_LATENT + 1 + 2 + (1 if has_answer else 0) + len(response_tokens) + (1 if has_response else 0)
    max_q_len = max_total_len - overhead
    if max_q_len < 1:
        # Trim response first if too long; then question
        if has_response and len(response_tokens) > 0:
            shortfall = 1 - max_q_len
            shrink = min(shortfall, len(response_tokens))
            response_tokens = response_tokens[: -shrink] if shrink > 0 else response_tokens
            overhead -= shrink
            max_q_len = max_total_len - overhead
        if max_q_len < 1:
            raise ValueError(
                f"max_total_len={max_total_len} too small after response trim; "
                f"overhead={overhead} leaves no room for question"
            )
    if len(q_tokens) > max_q_len:
        q_tokens = q_tokens[:max_q_len]

    q_len = len(q_tokens)
    latent_positions = list(range(q_len + 1, q_len + 1 + N_LATENT))

    input_ids: list[int] = list(q_tokens)
    input_ids.append(tok.start_latent_token_id)
    input_ids.extend([tok.latent_token_id] * N_LATENT)
    input_ids.append(tok.end_latent_token_id)
    input_ids.append(_HASH_TOKEN_ID)
    input_ids.append(_SPACE_TOKEN_ID)

    # answer_position is always the SPACE position
    answer_position = len(input_ids) - 1

    if has_answer:
        input_ids.append(_TRUE_TOKEN_ID if answer == "True" else _FALSE_TOKEN_ID)

    response_start = len(input_ids)  # one past True/False (or the slot where it would go at inference)

    if has_response:
        input_ids.extend(response_tokens)
        input_ids.append(tok.eos_token_id)

    return input_ids, latent_positions, answer_position, response_start, len(input_ids)


def build_v5_phase3_batch(
    tok: CoconutTokenizer,
    examples: Sequence[dict],
    *,
    max_total_len: int = 512,
    max_response_tokens: int = 80,
    pad_token_id: int | None = None,
    inference: bool = False,
    device: torch.device | str = "cpu",
) -> dict:
    """Build a batched V5 Phase 3 training (or inference) batch.

    Args:
        tok: tokenizer.
        examples: list of dicts with ``question``, ``answer``, optional ``steps``
            / ``proof_chain``, and ``task``. Response text is built from
            ``normalised_response(ex)`` (reuses Paper 6 §5.2's templates).
        inference: if True, build inference-layout sequences (no True/False, no
            response, no eos). MLP at h[" "] is the answer slot at index = T-1.
        max_response_tokens: per-example cap on the response tail. 80 is the
            §A.6 default, ~one full proof chain for the multi-task data.

    Returns dict with:
        input_ids:        Tensor[B, T] int64
        latent_positions: Tensor[B, K=4] int64
        answer_position:  Tensor[B] int64 (SPACE position; MLP reads here)
        response_start:   Tensor[B] int64 (first response token position)
        attention_mask:   Tensor[B, T] int64 — 1 at real tokens
        lm_question_mask: Tensor[B, T-1] float32 — V5 §3.2 mask, training only
        lm_response_mask: Tensor[B, T-1] float32 — response-tail supervision, training only
        labels:           Tensor[B] int64 (0=False, 1=True for MLP-CE)
        seq_lengths:      Tensor[B] int64
        tasks:            list[str]
    """
    if pad_token_id is None:
        pad_token_id = tok.pad_token_id

    B = len(examples)
    T = max_total_len

    input_ids = np.full((B, T), pad_token_id, dtype=np.int64)
    latent_positions = np.zeros((B, N_LATENT), dtype=np.int64)
    answer_position = np.zeros(B, dtype=np.int64)
    response_start_arr = np.zeros(B, dtype=np.int64)
    attention_mask = np.zeros((B, T), dtype=np.int64)
    lm_question_mask = np.zeros((B, T - 1), dtype=np.float32)
    lm_response_mask = np.zeros((B, T - 1), dtype=np.float32)
    labels = np.zeros(B, dtype=np.int64)
    seq_lengths = np.zeros(B, dtype=np.int64)
    tasks: list[str] = []

    for i, ex in enumerate(examples):
        if inference:
            answer = None
            response_text = None
        else:
            answer = ex["answer"]
            response_text = normalised_response(ex)

        ids, lpos, apos, rstart, slen = encode_v5_phase3_sequence(
            tok, ex["question"], answer, response_text,
            max_total_len=T, max_response_tokens=max_response_tokens,
        )
        input_ids[i, :slen] = ids
        latent_positions[i, :] = lpos
        answer_position[i] = apos
        response_start_arr[i] = rstart
        attention_mask[i, :slen] = 1
        seq_lengths[i] = slen
        gt_answer = ex.get("answer")
        labels[i] = 1 if gt_answer == "True" else 0
        tasks.append(ex.get("task", ""))

        if not inference:
            # lm_question_mask: 1 at shifted-coord positions 0..apos (predicting q+start+latents+end+"###"+" "+TF)
            # EXCEPT apos-1 (predicting " " from h["###"], the §3.2 skip).
            # apos is the SPACE position; apos+1 = TF position; predicting TF at shifted-coord apos.
            # So lm_question_mask covers shifted-coord [0..apos], skipping (apos-1).
            for j in range(apos + 1):
                if j < T - 1:
                    lm_question_mask[i, j] = 1.0
            skip_idx = apos - 1  # predicts " " from h["###"]
            if 0 <= skip_idx < T - 1:
                lm_question_mask[i, skip_idx] = 0.0

            # lm_response_mask: 1 at shifted-coord positions (apos+1) .. (slen-2)
            # (predicting r1 from h[TF], r2 from h[r1], ..., eos from h[r_n]).
            # rstart = apos+2 = first response token; predicting it via shifted-coord
            # position apos+1 (logits at TF position).
            for j in range(apos + 1, slen - 1):
                if 0 <= j < T - 1:
                    lm_response_mask[i, j] = 1.0

    return {
        "input_ids": torch.from_numpy(input_ids).to(device),
        "latent_positions": torch.from_numpy(latent_positions).to(device),
        "answer_position": torch.from_numpy(answer_position).to(device),
        "response_start": torch.from_numpy(response_start_arr).to(device),
        "attention_mask": torch.from_numpy(attention_mask).to(device),
        "lm_question_mask": torch.from_numpy(lm_question_mask).to(device),
        "lm_response_mask": torch.from_numpy(lm_response_mask).to(device),
        "labels": torch.from_numpy(labels).to(device),
        "seq_lengths": torch.from_numpy(seq_lengths).to(device),
        "tasks": tasks,
    }


__all__ = [
    "encode_v5_phase3_sequence",
    "build_v5_phase3_batch",
]
