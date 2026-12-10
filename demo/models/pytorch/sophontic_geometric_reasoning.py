#!/usr/bin/env python3
"""Portable bridge from InferenceRequest/v1 to Response/v1."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors


DEFAULT_RUNTIME = Path(__file__).resolve().parent


def _runtime_path() -> Path:
    return DEFAULT_RUNTIME


def _load_model(checkpoint: Path, device: torch.device):
    runtime = _runtime_path()
    if not runtime.is_dir():
        raise SystemExit(f"runtime source is absent: {runtime}")
    sys.path.insert(0, str(runtime))

    from holodiff.gpt2 import GPT2CoconutConfig, GPT2CoconutModel
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer

    tokenizer = build_gpt2_coconut_tokenizer()
    state = load_safetensors(str(checkpoint / "latent.safetensors" if checkpoint.is_dir() else checkpoint), device="cpu")
    token_rows, embedding_dim = state["token_embedding.weight"].shape
    position_rows = state["position_embedding.weight"].shape[0]
    layer_count = 1 + max(
        int(key.split(".")[1]) for key in state if key.startswith("blocks.")
    )
    config = GPT2CoconutConfig(
        vocab_size=int(token_rows),
        max_seq_len=int(position_rows),
        n_layer=layer_count,
        n_head=12,
        n_embd=int(embedding_dim),
        layer_norm_epsilon=1e-5,
    )
    model = GPT2CoconutModel(config, latent_token_id=tokenizer.latent_token_id)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, tokenizer, int(position_rows)


@torch.inference_mode()
def _predict_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_total_len: int,
    device: torch.device,
) -> list[str]:
    from holodiff.data import N_LATENT
    from holodiff.v5_chain_forward import v5_chain_forward
    from holodiff.v5_phase3_data import build_v5_phase3_batch

    batch = build_v5_phase3_batch(
        tokenizer,
        [
            {"question": prompt, "answer": None, "task": "_demo"}
            for prompt in prompts
        ],
        max_total_len=max_total_len,
        inference=True,
        device=device,
    )
    sequence_length = int(batch["seq_lengths"].max().item())
    input_ids = batch["input_ids"][:, :sequence_length]
    attention_mask = batch["attention_mask"][:, :sequence_length]
    output = v5_chain_forward(
        model,
        input_ids,
        latent_positions=batch["latent_positions"],
        attention_mask=attention_mask,
        k_steps=N_LATENT,
    )
    batch_indices = torch.arange(len(prompts), device=device)
    answer_positions = batch["answer_position"]
    token_ids = output.final_logits[
        batch_indices, answer_positions, :
    ].argmax(dim=-1).tolist()
    return [tokenizer.decode([int(token_id)]).strip() for token_id in token_ids]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke-one-pair-per-level", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.model_id != "sophontic-geometric-reasoning-124m":
        raise SystemExit("adapter received the wrong public model ID")
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    checkpoint = Path(args.checkpoint).resolve()
    model, tokenizer, max_total_len = _load_model(checkpoint, device)
    rows = [
        json.loads(line)
        for line in Path(args.requests).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.smoke_one_pair_per_level:
        selected_pair_ids: list[str] = []
        for level in range(1, 11):
            marker = f"minibench-l{level}-"
            pair_id = next(
                row["pair_id"] for row in rows if marker in row["pair_id"]
            )
            selected_pair_ids.append(pair_id)
        selected = set(selected_pair_ids)
        rows = [row for row in rows if row["pair_id"] in selected]
    if args.limit is not None:
        rows = rows[: args.limit]
    target = Path(args.responses)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with target.open("w", encoding="utf-8") as handle:
        for offset in range(0, len(rows), args.batch_size):
            request_batch = rows[offset : offset + args.batch_size]
            for row in request_batch:
                if row.get("model_id") != args.model_id:
                    raise SystemExit("request model ID does not match adapter model ID")
            outputs = _predict_batch(
                model,
                tokenizer,
                [row["prompt"] for row in request_batch],
                max_total_len,
                device,
            )
            for row, output in zip(request_batch, outputs, strict=True):
                response = {
                    "schema_version": "perturbation-paradigm/InferenceResponse/v1",
                    "request_id": row["request_id"],
                    "output": output,
                }
                handle.write(
                    json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n"
                )
            handle.flush()
            completed = min(offset + args.batch_size, len(rows))
            if completed % 100 == 0 or completed == len(rows):
                elapsed = time.monotonic() - started
                print(
                    f"completed {completed}/{len(rows)} requests in {elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )


if __name__ == "__main__":
    main()
