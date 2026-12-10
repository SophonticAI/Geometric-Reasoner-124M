"""V5 / Phase 3a data builder.

Sequence layout per Paper 4's authoritative `train_paper4_mlp_pilot.py::
build_training_sequence` (the actual V5 multi-task pilot, not MLX
supervised.py's COCONUT curriculum builder which has a different layout):

    Training:
      [ question_tokens (incl trailing \\n) ]
      [ start_latent_token ]
      [ latent_token × K=4 ]
      [ end_latent_token ]
      [ "###" token (id 21017) ]
      [ " " single-space token (id 220) ]
      [ "True" or "False" token (id 17821 / 25101) ]      # last token, NO eos

    Inference:
      ... up through " " ; no True/False appended.

Positions of interest per example (training layout, T = q_len + 9):
  - latent_positions  = [q_len+1, q_len+2, q_len+3, q_len+4]
  - end_latent_pos    = q_len+5
  - "###" pos         = q_len+6
  - SPACE pos         = q_len+7  ← MLP reads h[space] here (= "answer position")
  - True/False pos    = q_len+8 = T-1

The MLP attaches at h[SPACE] (`hidden[:, -2, :]` per train_paper4_mlp_pilot
line 239), NOT at h[True/False]. The space position's hidden state is the
one whose lm_head logit predicts the True/False token by next-token-CE; it
is also the one the MLP reads via rank-256 supervision. CRUCIALLY, h[space]
is computed under causal attention BEFORE the True/False token, so it
cannot see the actual answer — proof-sensitivity is forced on the latent
block + question + markers.

Loss masking (Paper 4 §3.2 fix, per `train_paper4_mlp_pilot.py:230`):
  In shifted-coord `[B, T-1]`, set `lm_mask[:, -2] = 0.0`. This skips the
  loss that predicts " " (space) from h["###"] — a trivial prediction that
  would otherwise dilute the gradient. The True/False prediction (from
  h[" "], at shifted-coord position -1) IS supervised — that's exactly the
  rank-1 lm_head signal whose reversal Paper 4 §4b.1 documents.

Eval (perturbation flip rate): use the INFERENCE layout (no True/False
appended). Then `answer_position = T_inf - 1 = q_len + 7` (the space, now
the last token). The MLP reads h[T_inf - 1] = h[" "]. No placeholder needed
— the chain runs without any answer token, h[" "] reflects the latent
block's proof-features, MLP→argmax gives the prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data import N_LATENT
from .tokenizer import CoconutTokenizer


# ---------------------------------------------------------------------------
# Per-example sequence encoder
# ---------------------------------------------------------------------------
_HASH_TOKEN_ID = 21017   # "###"
_SPACE_TOKEN_ID = 220    # " " (single-space)
_TRUE_TOKEN_ID = 17821   # "True"
_FALSE_TOKEN_ID = 25101  # "False"


def encode_v5_sequence(
    tok: CoconutTokenizer,
    question: str,
    answer: str | None,
    *,
    max_total_len: int,
) -> tuple[list[int], list[int], int, int]:
    """Build a Phase 3a input_ids sequence for one example, matching Paper 4's
    `train_paper4_mlp_pilot.py::build_training_sequence`.

    Training (answer is "True"/"False"):
      input_ids = q_tokens + [start_latent] + [latent]*K + [end_latent]
                  + [21017 ("###"), 220 (" "), 17821/25101 (True/False)]
      → length = q_len + 9; T-1 = True/False; T-2 = " "; T-3 = "###"

    Inference (answer is None):
      input_ids = q_tokens + [start_latent] + [latent]*K + [end_latent]
                  + [21017 ("###"), 220 (" ")]                  # NO True/False appended
      → length = q_len + 8; T-1 = " " (the position MLP reads for prediction)

    Returns ``(input_ids, latent_positions, answer_position, seq_len)``:
      - latent_positions: K=4 absolute slot indices
      - answer_position:  index where MLP reads `final_hidden[:, answer_position, :]`.
                          Always the SPACE position regardless of layout —
                          T-2 in training (one before True/False), T-1 in inference.
      - seq_len: len(input_ids) before padding
    """
    q_tokens = tok.encode_question(question)
    if answer is not None and answer not in ("True", "False"):
        raise ValueError(f"answer must be 'True'/'False'/None, got {answer!r}")
    has_answer = answer is not None

    # Fixed overhead: start_latent + 4 latents + end_latent + "###" + " " (+ True/False if training)
    fixed_overhead = 1 + N_LATENT + 1 + 2 + (1 if has_answer else 0)
    max_q_len = max_total_len - fixed_overhead
    if max_q_len < 1:
        raise ValueError(
            f"max_total_len={max_total_len} too small; need at least "
            f"{fixed_overhead + 1} for fixed overhead + 1 question token"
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
    if has_answer:
        input_ids.append(_TRUE_TOKEN_ID if answer == "True" else _FALSE_TOKEN_ID)
        # answer_position = SPACE position = T-2 (one before True/False)
        answer_position = len(input_ids) - 2
    else:
        # answer_position = SPACE position = T-1 (last token at inference)
        answer_position = len(input_ids) - 1

    return input_ids, latent_positions, answer_position, len(input_ids)


# ---------------------------------------------------------------------------
# Batch builder (PyTorch tensors out)
# ---------------------------------------------------------------------------
def build_v5_replication_batch(
    tok: CoconutTokenizer,
    examples: Sequence[dict],
    *,
    max_total_len: int = 384,
    pad_token_id: int | None = None,
    inference: bool = False,
    device: torch.device | str = "cpu",
) -> dict:
    """Build a batched V5 replication training (or inference) batch.

    Args:
        tok: CoconutTokenizer with start_latent / latent / end_latent / pad ids.
        examples: list of dicts with at least ``question`` and ``answer``
            ("True"/"False"; not required when ``inference=True``) and optional
            ``task``.
        max_total_len: per-sequence cap; right-padded to this length.
        pad_token_id: defaults to tok.pad_token_id.
        inference: if True, build inference-layout sequences (no True/False
            token appended). Used for the perturbation flip-rate eval where
            the MLP at h[" "] supplies the prediction without ever seeing the
            answer token. Per `train_paper4_mlp_pilot.py::build_inference_sequence`.
        device: tensor device.

    Returns dict with:
        input_ids:        Tensor[B, T] int64
        latent_positions: Tensor[B, K=4] int64
        answer_position:  Tensor[B] int64 — index of the SPACE position (where MLP reads)
        attention_mask:   Tensor[B, T] int64 — 1 at real tokens, 0 at padding
        lm_question_mask: Tensor[B, T-1] float32 — only populated for training batches.
                          Per Paper 4 §3.2: 1 at positions 0..seq_len-2 EXCEPT
                          shifted-coord index (seq_len-3) which predicts " "
                          from h["###"] (the §3.2 skip). The True/False
                          prediction at shifted-coord index (seq_len-2) IS
                          supervised — that's the rank-1 lm_head signal whose
                          reversal Paper 4 §4b.1 documents.
        labels:           Tensor[B] int64 (0=False, 1=True for the MLP-CE).
                          For inference batches, derived from each example's
                          ground-truth answer for scoring purposes.
        seq_lengths:      Tensor[B] int64 (real, unpadded)
        tasks:            list[str]
    """
    if pad_token_id is None:
        pad_token_id = tok.pad_token_id

    B = len(examples)
    T = max_total_len

    input_ids = np.full((B, T), pad_token_id, dtype=np.int64)
    latent_positions = np.zeros((B, N_LATENT), dtype=np.int64)
    answer_position = np.zeros(B, dtype=np.int64)
    attention_mask = np.zeros((B, T), dtype=np.int64)
    lm_question_mask = np.zeros((B, T - 1), dtype=np.float32)
    labels = np.zeros(B, dtype=np.int64)
    seq_lengths = np.zeros(B, dtype=np.int64)
    tasks: list[str] = []

    for i, ex in enumerate(examples):
        answer = None if inference else ex["answer"]
        ids, lpos, apos, slen = encode_v5_sequence(
            tok, ex["question"], answer, max_total_len=T
        )
        input_ids[i, :slen] = ids
        latent_positions[i, :] = lpos
        answer_position[i] = apos
        attention_mask[i, :slen] = 1
        seq_lengths[i] = slen
        gt_answer = ex.get("answer")
        labels[i] = 1 if gt_answer == "True" else 0
        tasks.append(ex.get("task", ""))

        if not inference:
            # Training mask. Layout: q + start + latent×4 + end + "###" + " " + True/False
            # T = slen, real positions 0..slen-1.
            # Shifted-coord [T-1]: position t predicts input_ids[t+1].
            # Per Paper 4 §3.2 (`train_paper4_mlp_pilot.py:230`): set
            # lm_mask[:, slen-3] = 0.0 — that's shifted-coord position predicting
            # input_ids[slen-2] = " ", a trivial prediction from h["###"] that
            # would dilute the gradient. The True/False prediction at
            # shifted-coord position slen-2 (predicting input_ids[slen-1] =
            # True/False from h[" "]) IS supervised — that's the rank-1 lm_head
            # readout whose reversal §4b.1 documents.
            lm_question_mask[i, : slen - 1] = 1.0
            skip_idx = slen - 3
            if 0 <= skip_idx < T - 1:
                lm_question_mask[i, skip_idx] = 0.0

    return {
        "input_ids": torch.from_numpy(input_ids).to(device),
        "latent_positions": torch.from_numpy(latent_positions).to(device),
        "answer_position": torch.from_numpy(answer_position).to(device),
        "attention_mask": torch.from_numpy(attention_mask).to(device),
        "lm_question_mask": torch.from_numpy(lm_question_mask).to(device),
        "labels": torch.from_numpy(labels).to(device),
        "seq_lengths": torch.from_numpy(seq_lengths).to(device),
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Multi-task example loader (schema-normalising)
# ---------------------------------------------------------------------------
def load_v5_examples(
    jsonl_path: str | Path, *, filter_true_false: bool = True
) -> list[dict]:
    """Load JSONL, normalise question/answer/task, optionally filter to T/F."""
    examples = []
    with open(jsonl_path) as f:
        for line in f:
            raw = json.loads(line)
            ex = {
                "question": raw.get("question") or raw.get("prompt"),
                "answer": raw.get("answer") or raw.get("expected"),
                "task": raw.get("task") or (raw.get("metadata") or {}).get("task_type") or "",
                "steps": raw.get("steps"),
                "proof_chain": raw.get("proof_chain"),
            }
            if filter_true_false and ex["answer"] not in ("True", "False"):
                continue
            examples.append(ex)
    return examples


__all__ = [
    "encode_v5_sequence",
    "build_v5_replication_batch",
    "load_v5_examples",
]
