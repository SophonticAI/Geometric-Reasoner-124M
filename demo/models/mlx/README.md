# MLX inference: foundation COCONUT and terminal CoT

This package runs the two original checkpoints through the historical greedy evaluator. It preserves the model and tokenizer source, latent-stage settings, and generated output strings. The evaluator clears completed Metal cache allocations after each token so long runs stay within memory.

Use an Apple Silicon Mac and Python 3.12. From the repository root:

```sh
python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r demo/models/mlx/requirements.lock.txt
.venv-mlx/bin/python -m pip install --no-deps -e demo/models/mlx
python3 demo/models/download.py all
.venv-mlx/bin/hf download openai-community/gpt2 \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --include config.json model.safetensors
```

For the private draft release, add `--github-cli` to the weight download command. The loader verifies the checkpoint and pinned GPT-2 base files by SHA-256, then runs offline. It uses the packaged runtime and keeps the caller's home directory unchanged.

## Run a condition

Generate the full shared-dataset input and run the foundation COCONUT condition:

```sh
python3 demo/evaluation/make_requests.py --format historical \
  --model-id gpt2-coconut-expanded-124m --output /tmp/coconut-input.jsonl
.venv-mlx/bin/lr-mlx-infer --model coconut-foundation \
  --input /tmp/coconut-input.jsonl --output /tmp/coconut-raw.jsonl
python3 demo/evaluation/score_responses.py --format historical \
  --responses /tmp/coconut-raw.jsonl --model-id gpt2-coconut-expanded-124m \
  --run-id local-coconut-reproduction --output /tmp/coconut-pair-results.jsonl
```

For CoT, use model ID `gpt2-cot-124m` and `lr-mlx-infer --model cot-terminal`. The foundation runs at latent stage 4; CoT runs at stage 0. Both retain the historical 1,024-token context and 256-token generation limit.

The foundation packet displays the historical parser's answer label, or its original unreadable-answer message. CoT retains the generated text. The scoring command preserves those original projections before applying the canonical pair scorer.

To use files elsewhere, pass `--checkpoint /path/to/checkpoint.safetensors` and either `--base-model /path/to/gpt2-snapshot` or `--hf-cache /path/to/huggingface/hub`. These paths resolve from the current working directory. The base snapshot must contain the exact pinned `config.json` and `model.safetensors`.

## Check recorded generations

The fixture contains one pair from each of the 60 level/family cells, with original raw generations and published answer events. To check either model:

```sh
.venv-mlx/bin/lr-mlx-verify --model coconut-foundation --report /tmp/coconut-verification.json
.venv-mlx/bin/lr-mlx-verify --model cot-terminal --report /tmp/cot-verification.json
```

Add `--limit 2` for a quick check of the first pair. The verifier also accepts the checkpoint and base-asset path options above. Reports compare exact raw output strings as well as parsed answers.

## Source and licenses

The underlying `autoresearch_coconut` runtime and evaluator come from the frozen research runtime identified in [the import record](../../provenance/mlx-imports.json). The launcher adapts path discovery and pins base assets; it does not change model arithmetic or generation. Config snapshots retain the original settings while omitting private training-file paths.

Upstream code retains its [MIT notice](LICENSE-MIT-AUTORESEARCH). The GPT-2 notice is in [LICENSE-MIT-GPT2](LICENSE-MIT-GPT2). Original Sophontic publication packaging uses the [BSD 3-Clause License with Explicit Patent Reservation](LICENSE-BSD-PATENT-RESERVATION); see [third-party notices](THIRD_PARTY_NOTICES.md).
