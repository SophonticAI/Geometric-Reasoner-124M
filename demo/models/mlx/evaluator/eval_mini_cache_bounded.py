#!/usr/bin/env python3
"""Memory-bounded implementation for the historical MiniBench evaluator.

The historical evaluator rebuilds a full-sequence autoregressive graph at each
token length. MLX retains those completed Metal allocations in its cache, which
can consume nearly all unified memory during long generations. This launcher
preserves the historical evaluator and replaces only its generation function
with a line-for-line equivalent that clears completed cache allocations after
each token has been materialized on the CPU.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mlx.core as mx
import numpy as np


ORIGINAL_EVALUATOR = Path(__file__).with_name("eval_mini_frozen.py")


def _load_original():
    spec = importlib.util.spec_from_file_location(
        "historical_minibench_eval_mini", ORIGINAL_EVALUATOR
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load historical evaluator: {ORIGINAL_EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


historical = _load_original()


def generate_greedy_cache_bounded(
    model,
    input_ids: list[int],
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    latent_positions: list[int] | None = None,
) -> list[int]:
    """Historical greedy generation with completed MLX cache reclamation."""
    tokens = list(input_ids)
    latent_position_batch = (latent_positions,) if latent_positions else None

    for step in range(max_new_tokens):
        model_input = mx.array([tokens], dtype=mx.int32)
        attention_mask = mx.ones_like(model_input)
        position_ids = mx.arange(model_input.shape[1], dtype=mx.int32).reshape(1, -1)
        current_latent_positions = latent_position_batch if step == 0 else None

        outputs = model(
            model_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            latent_positions=current_latent_positions,
            feedback_mode="direct",
        )
        next_logits = np.array(outputs.logits[0, -1])
        next_token = int(np.argmax(next_logits))
        tokens.append(next_token)

        del outputs, next_logits, model_input, attention_mask, position_ids
        mx.clear_cache()

        if eos_token_id is not None and next_token == eos_token_id:
            break
    return tokens[len(input_ids) :]


historical.generate_greedy = generate_greedy_cache_bounded


def main() -> None:
    """Run the frozen evaluator through the cache-bounded generation path."""
    historical.main()


if __name__ == "__main__":
    main()
