#!/usr/bin/env python3
"""Vanilla GPT-2 sensitivity analysis with a boolean-only readout.

The model weights and puzzle prompts are unchanged. The intervention is limited
to selecting the higher next-token logit among the two answer-contract labels,
which separates task performance from open-vocabulary answer-format adherence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


DEFAULT_RUNTIME = Path(__file__).resolve().parent
FROZEN_MODEL_ID = "openai-community/gpt2"
FROZEN_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def _runtime_path() -> Path:
    return DEFAULT_RUNTIME


def _load_model(device: torch.device):
    runtime = _runtime_path()
    if not runtime.is_dir():
        raise SystemExit(f"runtime source is absent: {runtime}")
    sys.path.insert(0, str(runtime))

    from holodiff.gpt2 import load_pretrained_gpt2_coconut_model
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer

    tokenizer = build_gpt2_coconut_tokenizer()
    model, metadata = load_pretrained_gpt2_coconut_model(
        model_id=FROZEN_MODEL_ID,
        revision=FROZEN_REVISION,
        tokenizer=tokenizer,
        max_seq_len=1024,
        latent_token_id=tokenizer.latent_token_id,
    )
    model.to(device).eval()
    return model, tokenizer, metadata


def _choice_token_ids(tokenizer, labels: list[str]) -> list[int]:
    token_ids: list[int] = []
    for label in labels:
        encoded = tokenizer.encode_plain(f" {label}")
        if len(encoded) != 1:
            raise SystemExit(f"answer label is not one GPT-2 token: {label!r}")
        token_ids.append(int(encoded[0]))
    if len(set(token_ids)) != len(token_ids):
        raise SystemExit("answer labels do not map to distinct GPT-2 tokens")
    return token_ids


@torch.inference_mode()
def _predict_batch(
    model,
    tokenizer,
    prompts: list[str],
    labels: list[str],
    choice_token_ids: list[int],
    device: torch.device,
) -> list[str]:
    from holodiff.attention import build_diffusion_attention_mask

    encoded = [tokenizer.encode_plain(prompt) for prompt in prompts]
    if any(not token_ids for token_ids in encoded):
        raise SystemExit("empty prompt reached vanilla format-rescue adapter")
    max_length = max(len(token_ids) for token_ids in encoded)
    if max_length > 1024:
        raise SystemExit(f"prompt exceeds frozen 1024-token context: {max_length}")

    input_ids = torch.full(
        (len(encoded), max_length),
        tokenizer.pad_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (len(encoded), max_length), dtype=torch.float32, device=device
    )
    lengths: list[int] = []
    for index, token_ids in enumerate(encoded):
        length = len(token_ids)
        lengths.append(length)
        input_ids[index, :length] = torch.tensor(token_ids, device=device)
        attention_mask[index, :length] = 1.0

    hidden = model._encode_inputs(input_ids, attention_mask=attention_mask)
    causal_mask = build_diffusion_attention_mask(
        max_length, mode="causal", device=device
    )
    for block in model.blocks:
        hidden = block(hidden, causal_mask)
    logits = model.lm_head(model.ln_f(hidden)).float()
    batch_indices = torch.arange(len(encoded), device=device)
    final_positions = torch.tensor(lengths, device=device) - 1
    answer_logits = logits[batch_indices, final_positions, :]
    choice_ids = torch.tensor(choice_token_ids, dtype=torch.long, device=device)
    selected = answer_logits.index_select(dim=-1, index=choice_ids).argmax(
        dim=-1
    ).tolist()
    return [labels[int(index)] for index in selected]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.model_id != "gpt2-vanilla-124m":
        raise SystemExit("adapter received the wrong public model ID")
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, tokenizer, metadata = _load_model(device)
    rows = [
        json.loads(line)
        for line in Path(args.requests).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no inference requests selected")
    labels = list(rows[0]["answer_labels"])
    if labels != ["True", "False"]:
        raise SystemExit("format rescue requires the canonical boolean labels")
    if any(list(row.get("answer_labels", [])) != labels for row in rows):
        raise SystemExit("inference requests disagree on answer labels")
    choice_token_ids = _choice_token_ids(tokenizer, labels)

    target = Path(args.responses)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with target.open("w", encoding="utf-8") as handle:
        for offset in range(0, len(rows), args.batch_size):
            request_batch = rows[offset : offset + args.batch_size]
            outputs = _predict_batch(
                model,
                tokenizer,
                [row["prompt"] for row in request_batch],
                labels,
                choice_token_ids,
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

    print(
        json.dumps(
            {
                "model_id": FROZEN_MODEL_ID,
                "revision": FROZEN_REVISION,
                "device": str(device),
                "requests": len(rows),
                "readout": "boolean_label_logit_restriction",
                "metadata": metadata,
            },
            sort_keys=True,
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
