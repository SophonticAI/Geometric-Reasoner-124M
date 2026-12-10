#!/usr/bin/env python3
"""Lightweight generation script for Mini Bench calibration.

Loads either base GPT-2 or a fine-tuned COCONUT checkpoint and generates answers
for candidate reasoning tasks. Greedy decoding (temperature 0) by default.

For COCONUT-trained models, properly constructs latent token prompts with
feedback passes, matching the training evaluation pipeline.

Usage:
    # Base GPT-2 (M1)
    python eval_mini.py --model base --input questions.jsonl --output results.jsonl

    # COCONUT checkpoint with latent stage
    python eval_mini.py --checkpoint /path/to/best.safetensors --stage 2 --steps 5 \
        --input questions.jsonl --output results.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Add the track src to path for model/tokenizer imports
for candidate in [
    Path(__file__).resolve().parents[1] / "runtime" / "coconut-curriculum",
    Path(os.environ.get("AUTORESEARCH_TRACK_DIR", ".")),
]:
    if (candidate / "src").exists():
        TRACK_DIR = candidate
        break
else:
    TRACK_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(TRACK_DIR / "src"))

from autoresearch_coconut.pretrained_gpt2 import (
    load_pretrained_gpt2_coconut_model,
)
from autoresearch_coconut.tokenizer import (
    build_gpt2_coconut_tokenizer,
    QUESTION_SUFFIX,
)

# ── Known checkpoints ──────────────────────────────────────────────
RUN_DIR = Path(os.environ.get("AUTORESEARCH_RUN_DIR", "runs/20260330T044606WITA"))
CHECKPOINTS = {
    "m2": RUN_DIR / "checkpoints/stage-final-stage0_textual-step00281.safetensors",
    "m3a": RUN_DIR / "checkpoints/stage-final-stage3_latent3-step01124.safetensors",
    "m3b": RUN_DIR / "checkpoints/stage-final-stage4_latent4-step01405.safetensors",
}
BASE_MODEL_ID = "openai-community/gpt2"


def build_model_and_tokenizer(
    checkpoint_path: Path | None = None,
    model_id: str = BASE_MODEL_ID,
    seq_len: int = 512,
):
    """Build a GPT-2 Coconut model and optionally load fine-tuned weights."""
    tokenizer = build_gpt2_coconut_tokenizer()
    model, metadata = load_pretrained_gpt2_coconut_model(
        model_id=model_id,
        revision=None,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        latent_token_id=tokenizer.latent_token_id,
    )
    if checkpoint_path is not None:
        model.load_weights(str(checkpoint_path), strict=False)
    mx.eval(model.parameters())
    return model, tokenizer


def build_coconut_input(
    tokenizer,
    prompt: str,
    stage: int = 0,
    n_steps: int = 5,
    c_thought: int = 1,
    include_special_markers: bool = True,
) -> tuple[list[int], list[int] | None]:
    """Build input token sequence with COCONUT latent tokens.

    For stage 0: just the question with newline suffix (no latent tokens).
    For stage N>0: question + <start_latent> + N*c_thought <latent> tokens + <end_latent>.

    Returns (input_ids, latent_positions).
    latent_positions is None for stage 0 (no feedback passes needed),
    or a list of positions in input_ids that are latent tokens.
    """
    # Encode question with the same suffix used during training
    question_tokens = tokenizer.encode_question(prompt)

    if stage <= 0:
        return question_tokens, None

    # Compute latent token count: stage * c_thought
    latent_token_count = min(stage, n_steps) * c_thought

    start_marker = [tokenizer.start_latent_token_id] if include_special_markers else []
    end_marker = [tokenizer.end_latent_token_id] if include_special_markers else []
    latent_tokens = [tokenizer.latent_token_id] * latent_token_count

    input_ids = question_tokens + start_marker + latent_tokens + end_marker
    # Latent positions: indices of the latent tokens in input_ids
    latent_start = len(question_tokens) + len(start_marker)
    latent_positions = list(range(latent_start, latent_start + latent_token_count))

    return input_ids, latent_positions


def generate_greedy(
    model,
    input_ids: list[int],
    max_new_tokens: int = 128,
    eos_token_id: int | None = None,
    latent_positions: list[int] | None = None,
) -> list[int]:
    """Greedy autoregressive generation with COCONUT feedback passes."""
    tokens = list(input_ids)

    # First forward pass: run with latent feedback if positions provided
    # The latent feedback passes happen on the INITIAL input only,
    # then autoregressive generation continues without them.
    lp = (latent_positions,) if latent_positions else None

    for step in range(max_new_tokens):
        model_input = mx.array([tokens], dtype=mx.int32)
        attention_mask = mx.ones_like(model_input)
        position_ids = mx.arange(model_input.shape[1], dtype=mx.int32).reshape(1, -1)

        # Only use latent_positions on the first forward pass
        # (after that, we're generating new tokens autoregressively)
        current_lp = lp if step == 0 else None

        outputs = model(
            model_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            latent_positions=current_lp,
            feedback_mode="direct",
        )
        next_logits = np.array(outputs.logits[0, -1])
        next_token = int(np.argmax(next_logits))
        tokens.append(next_token)
        if eos_token_id is not None and next_token == eos_token_id:
            break
    return tokens[len(input_ids):]


def run_single(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    stage: int = 0,
    n_steps: int = 5,
    c_thought: int = 1,
) -> dict:
    """Run a single prompt through the model and return results."""
    input_ids, latent_positions = build_coconut_input(
        tokenizer, prompt, stage=stage, n_steps=n_steps, c_thought=c_thought,
    )
    t0 = time.time()
    output_ids = generate_greedy(
        model, input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        latent_positions=latent_positions,
    )
    elapsed = time.time() - t0
    output_text = tokenizer.decode(output_ids)
    return {
        "prompt": prompt,
        "output": output_text,
        "output_tokens": len(output_ids),
        "elapsed_seconds": round(elapsed, 3),
        "stage": stage,
        "latent_positions": len(latent_positions) if latent_positions else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Mini Bench eval script")
    parser.add_argument("--model", choices=["base", "m2", "m3a", "m3b"],
                        help="Named model to load")
    parser.add_argument("--checkpoint", type=str,
                        help="Path to a specific .safetensors checkpoint")
    parser.add_argument("--prompt", type=str,
                        help="Single prompt to evaluate")
    parser.add_argument("--input", type=str,
                        help="JSONL file with questions (each line: {\"id\": ..., \"prompt\": ...})")
    parser.add_argument("--output", type=str,
                        help="JSONL output file for results")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Max new tokens to generate (default: 256). "
                             "L4+ problems need 200+ tokens for full reasoning chains.")
    parser.add_argument("--seq-len", type=int, default=512,
                        help="Model sequence length (default: 512)")
    parser.add_argument("--stage", type=int, default=0,
                        help="COCONUT curriculum stage (0=textual, N=N latent steps). "
                             "Must match the stage the checkpoint was trained at.")
    parser.add_argument("--steps", type=int, default=5,
                        help="Number of reasoning steps in the problems (for latent token count)")
    parser.add_argument("--c-thought", type=int, default=1,
                        help="c_thought parameter (latent tokens per step)")
    args = parser.parse_args()

    # Resolve checkpoint
    checkpoint_path = None
    model_label = "base"
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        model_label = checkpoint_path.stem
    elif args.model and args.model != "base":
        checkpoint_path = CHECKPOINTS.get(args.model)
        if checkpoint_path is None or not checkpoint_path.exists():
            print(f"ERROR: Checkpoint for {args.model} not found at {checkpoint_path}", file=sys.stderr)
            sys.exit(1)
        model_label = args.model

    # Determine stage from checkpoint name or --stage flag
    stage = args.stage
    if stage == 0 and checkpoint_path and "latent" in str(checkpoint_path).lower():
        # Try to infer stage from checkpoint name
        import re
        m = re.search(r"latent(\d+)", str(checkpoint_path))
        if m:
            stage = int(m.group(1))
            print(f"Auto-detected stage={stage} from checkpoint name", file=sys.stderr)

    print(f"Loading model: {model_label}" + (f" ({checkpoint_path})" if checkpoint_path else " (base GPT-2)"),
          file=sys.stderr)
    if stage > 0:
        print(f"COCONUT stage={stage}, steps={args.steps}, c_thought={args.c_thought}", file=sys.stderr)

    model, tokenizer = build_model_and_tokenizer(
        checkpoint_path=checkpoint_path,
        seq_len=args.seq_len,
    )
    print(f"Model loaded.", file=sys.stderr)

    results = []

    if args.prompt:
        result = run_single(model, tokenizer, args.prompt, args.max_tokens,
                           stage=stage, n_steps=args.steps, c_thought=args.c_thought)
        result["model"] = model_label
        results.append(result)
        print(json.dumps(result, indent=2))

    elif args.input:
        input_path = Path(args.input)
        with open(input_path) as f:
            questions = [json.loads(line) for line in f if line.strip()]
        for q in questions:
            prompt = q["prompt"]
            result = run_single(model, tokenizer, prompt, args.max_tokens,
                              stage=stage, n_steps=args.steps, c_thought=args.c_thought)
            result["model"] = model_label
            result["question_id"] = q.get("id", "unknown")
            results.append(result)
            status = "OK" if result["output_tokens"] > 0 else "EMPTY"
            print(f"  {result['question_id']}: {status} ({result['output_tokens']} tokens, {result['elapsed_seconds']}s)",
                  file=sys.stderr)

        # Truncation check
        n_at_limit = sum(1 for r in results if r["output_tokens"] >= args.max_tokens)
        if n_at_limit > 0:
            pct = n_at_limit / len(results) * 100
            print(f"WARNING: {n_at_limit}/{len(results)} ({pct:.0f}%) outputs hit the "
                  f"{args.max_tokens}-token limit. Consider increasing --max-tokens.",
                  file=sys.stderr)

        if args.output:
            with open(args.output, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")
            print(f"Wrote {len(results)} results to {args.output}", file=sys.stderr)
        else:
            for r in results:
                print(json.dumps(r))

    else:
        print("ERROR: Provide either --prompt or --input", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
