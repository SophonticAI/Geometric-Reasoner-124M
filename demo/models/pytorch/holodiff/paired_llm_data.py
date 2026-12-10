"""Data pipeline for the paired-LLM extension (PyTorch port of MLX v2).

Two latent-side input formats:
  - "phase2": question + "\\n### " + [MASK]. Bidirectional GPT-2 forward; the
    full hidden-state sequence is K/V (variable length, padded, key-padded).
  - "variantc": question + [latent x N_LATENT] + [MASK] x 3. Run through Variant C
    chain_forward; K/V is the K=4 final-step slot states (no padding mask needed).

The LLM-side input is identical for both substrates: question + "\\n" + response,
with loss masked to response positions only. Response text comes from rich
reasoning templates (`steps` for train, `proof_chain + answer` for eval) per
the four MLX lessons (no Minimal templates).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .data import N_LATENT


PAIRED_LLM_SEPARATOR = "\n"
PHASE2_LATENT_SUFFIX = "\n### "


# ---------------------------------------------------------------------------
# Response templates (verbatim port from MLX paired_llm_response_templates.py)
# ---------------------------------------------------------------------------
def response_from_steps(steps: Sequence[str]) -> str:
    return " ".join(s.strip() for s in steps)


def response_from_proof_chain(proof_chain: Sequence[str], answer: str) -> str:
    chain_text = " ".join(s.strip() for s in proof_chain)
    return f"{chain_text} Therefore the answer is {answer}."


def normalised_response(example: dict) -> str:
    """Canonical response string for an example regardless of train vs eval schema.

    Rich templates produce ~30-80 response tokens of natural reasoning, every
    position carrying gradient pressure through the cross-attention. The
    Minimal-template fallback (last branch) is a last-resort signal-free path
    and should not be hit for ConvergeMini/DivergeMini examples.
    """
    if "steps" in example and example["steps"]:
        return response_from_steps(example["steps"])
    if "proof_chain" in example and example.get("answer"):
        return response_from_proof_chain(example["proof_chain"], example["answer"])
    if "answer" in example:
        return f"The answer is {example['answer']}."
    raise ValueError(f"Cannot build response for example: {list(example.keys())}")


# ---------------------------------------------------------------------------
# Data loader (verbatim port; schema-normalises train vs eval)
# ---------------------------------------------------------------------------
def load_examples(jsonl_path: str | Path, filter_true_false: bool = True) -> list[dict]:
    examples = []
    with open(jsonl_path) as f:
        for line in f:
            raw = json.loads(line)
            ex = {
                "question": raw.get("question") or raw.get("prompt"),
                "answer": raw.get("answer") or raw.get("expected"),
                "task": raw.get("task") or (raw.get("metadata") or {}).get("task_type"),
                "steps": raw.get("steps"),
                "proof_chain": raw.get("proof_chain"),
            }
            if filter_true_false and ex["answer"] not in ("True", "False"):
                continue
            examples.append(ex)
    return examples


def get_answer_token_ids(tok) -> tuple[int, int]:
    """Single-token IDs for " True" and " False" as they appear post-space in
    a response. Both are single GPT-2 tokens."""
    true_id = tok.encode_plain(" True")[-1]
    false_id = tok.encode_plain(" False")[-1]
    return true_id, false_id


# ---------------------------------------------------------------------------
# Per-example latent-side encoder
# ---------------------------------------------------------------------------
def encode_latent_phase2(
    tok, question: str, mask_token_id: int, max_question_len: int
) -> tuple[list[int], int]:
    q_tokens = tok.encode_plain(question)
    suffix = tok.encode_plain(PHASE2_LATENT_SUFFIX)
    seq = list(q_tokens) + list(suffix)
    if len(seq) >= max_question_len:
        seq = seq[: max_question_len - 1]
    seq.append(mask_token_id)
    return seq, len(seq)


def encode_latent_variantc(
    tok, question: str, mask_token_id: int, max_question_len: int
) -> tuple[list[int], list[int]]:
    """Variant C inference-sequence layout: q + [latent x N_LATENT] + [MASK] x 3.

    Returns (input_ids, latent_positions). The latent positions sit at
    [q_len, q_len+1, q_len+2, q_len+3] and are overwritten with continuous
    state inside chain_forward.
    """
    q_tokens = tok.encode_plain(question)
    # Reserve room for N_LATENT placeholders + 3 MASK tokens after the question.
    reserve = N_LATENT + 3
    if len(q_tokens) + reserve > max_question_len:
        q_tokens = q_tokens[: max_question_len - reserve]
    latent_placeholder = [tok.latent_token_id] * N_LATENT
    suffix_mask = [mask_token_id] * 3
    seq = list(q_tokens) + latent_placeholder + suffix_mask
    latent_positions = list(range(len(q_tokens), len(q_tokens) + N_LATENT))
    return seq, latent_positions


# ---------------------------------------------------------------------------
# Batch builder (PyTorch tensors out)
# ---------------------------------------------------------------------------
def build_paired_batch_v2(
    tok,
    examples: list[dict],
    mask_token_id: int,
    *,
    latent_format: str = "phase2",
    max_question_len: int = 240,
    max_total_len: int = 512,
    device: torch.device | str = "cpu",
) -> dict:
    """Build a paired-LLM training/eval batch.

    Latent side is per-example (variable shape — pass through one at a time in
    the trainer). LLM side is padded to `max_total_len` and batched.

    Returns dict with:
      - latent_input_ids:        list[Tensor[T_q_i]]  (per example)
      - latent_lengths:          Tensor[B] int        (Phase 2: real seq length;
                                                       Variant C: full seq length)
      - latent_positions:        list[list[int]] | None
                                                       (Variant C: per-example
                                                        N_LATENT positions; Phase 2: None)
      - llm_input_ids:           Tensor[B, T_total]   int, zero-padded
      - llm_loss_mask:           Tensor[B, T_total-1] float32 (1 at predicting positions)
      - response_starts:         Tensor[B] int        (first response token index)
      - llm_lengths:             Tensor[B] int        (real unpadded length)
      - labels:                  Tensor[B] int        (0=False, 1=True)
      - tasks:                   list[str]
    """
    if latent_format not in ("phase2", "variantc"):
        raise ValueError(f"latent_format must be 'phase2' or 'variantc', got {latent_format!r}")

    B = len(examples)
    sep_tokens = tok.encode_plain(PAIRED_LLM_SEPARATOR)

    latent_input_ids_list: list[torch.Tensor] = []
    latent_lengths = np.zeros(B, dtype=np.int64)
    latent_positions_list: list[list[int]] | None = [] if latent_format == "variantc" else None

    llm_input_ids = np.zeros((B, max_total_len), dtype=np.int64)
    llm_loss_mask = np.zeros((B, max_total_len - 1), dtype=np.float32)
    response_starts = np.zeros(B, dtype=np.int64)
    llm_lengths = np.zeros(B, dtype=np.int64)
    labels = np.zeros(B, dtype=np.int64)
    tasks: list[str] = []

    for i, ex in enumerate(examples):
        # --- Latent reasoner input ---
        if latent_format == "phase2":
            seq, ql = encode_latent_phase2(tok, ex["question"], mask_token_id, max_question_len)
            latent_input_ids_list.append(torch.tensor(seq, dtype=torch.long))
            latent_lengths[i] = ql
        else:  # variantc
            seq, lpos = encode_latent_variantc(tok, ex["question"], mask_token_id, max_question_len)
            latent_input_ids_list.append(torch.tensor(seq, dtype=torch.long))
            latent_lengths[i] = len(seq)
            latent_positions_list.append(lpos)

        # --- Paired LLM input: question + separator + response ---
        q_tokens_for_llm = tok.encode_plain(ex["question"])
        response_text = normalised_response(ex)
        r_tokens = tok.encode_plain(response_text)

        budget = max_total_len - len(sep_tokens) - 1
        if len(q_tokens_for_llm) + len(r_tokens) > budget:
            # Trim response first (preserves question context); rare in practice.
            r_tokens = r_tokens[: budget - len(q_tokens_for_llm)]
        full_input = list(q_tokens_for_llm) + list(sep_tokens) + list(r_tokens)
        L = len(full_input)
        llm_input_ids[i, :L] = full_input
        llm_lengths[i] = L

        rs = len(q_tokens_for_llm) + len(sep_tokens)  # first response token
        response_starts[i] = rs
        # llm_loss_mask[k] = 1 iff target llm_input_ids[k+1] is a response token,
        # i.e. iff k+1 in [rs, L-1], i.e. iff k in [rs-1, L-2].
        if rs - 1 >= 0 and L - 1 >= rs:
            llm_loss_mask[i, rs - 1 : L - 1] = 1.0

        labels[i] = 1 if ex["answer"] == "True" else 0
        tasks.append(ex.get("task", "?"))

    return {
        "latent_input_ids": [t.to(device) for t in latent_input_ids_list],
        "latent_lengths": torch.from_numpy(latent_lengths).to(device),
        "latent_positions": latent_positions_list,
        "llm_input_ids": torch.from_numpy(llm_input_ids).to(device),
        "llm_loss_mask": torch.from_numpy(llm_loss_mask).to(device),
        "response_starts": torch.from_numpy(response_starts).to(device),
        "llm_lengths": torch.from_numpy(llm_lengths).to(device),
        "labels": torch.from_numpy(labels).to(device),
        "tasks": tasks,
    }


__all__ = [
    "PAIRED_LLM_SEPARATOR",
    "PHASE2_LATENT_SUFFIX",
    "response_from_steps",
    "response_from_proof_chain",
    "normalised_response",
    "load_examples",
    "get_answer_token_ids",
    "build_paired_batch_v2",
    "encode_latent_phase2",
    "encode_latent_variantc",
]
