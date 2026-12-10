# Model packages

The three trained checkpoints used in the recorded comparison are release assets. Their exact hashes, sizes, runtime mappings, and dataset binding are in [manifest.json](manifest.json).

| Condition | Checkpoint | Size | Runtime |
| --- | --- | ---: | --- |
| Sophontic Reasoner | Phase 4b, step 1000 | 652 MB | PyTorch |
| Foundation COCONUT | Foundation stage, step 3500 | 655 MB | MLX |
| Textual chain-of-thought | Terminal stage, step 1000 | 655 MB | MLX |

The vanilla condition uses upstream `openai-community/gpt2` at commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Its format-rescued readout chooses between the `True` and `False` token logits. The Sophontic condition uses the language-head answer readout after four latent positions. The foundation COCONUT checkpoint is the 60.47% condition in the recorded comparison.

## Download

From the repository root:

```sh
python3 demo/models/download.py all
```

To download just one model, replace `all` with `sophontic`, `coconut`, or `cot`. Files are placed in the ignored `demo/models/weights/` directory and verified before use. The weights stay outside ordinary Git history.

While the release is a private draft, use authenticated GitHub CLI access:

```sh
python3 demo/models/download.py all --github-cli
```

The public download URLs become available when the repository and release are published.

## PyTorch inference

Python 3.12 is the verified environment. Create a virtual environment and install the pinned dependencies:

```sh
python3.12 -m venv .venv-pytorch
.venv-pytorch/bin/python -m pip install -r demo/models/pytorch/requirements-lock.txt
```

Generate the requests and run the Sophontic model:

```sh
python3 demo/evaluation/make_requests.py \
  --model-id sophontic-geometric-reasoning-124m --output /tmp/sophontic-requests.jsonl
.venv-pytorch/bin/python demo/models/pytorch/sophontic_geometric_reasoning.py \
  --checkpoint demo/models/weights/sophontic-reasoner-phase4b-step1000.safetensors \
  --requests /tmp/sophontic-requests.jsonl --responses /tmp/sophontic-responses.jsonl \
  --model-id sophontic-geometric-reasoning-124m --device cpu
```

For vanilla GPT-2, generate requests with `--model-id gpt2-vanilla-124m` and use `pytorch/vanilla_gpt2_format_rescue.py`, omitting `--checkpoint`. Its loader fetches the pinned upstream model. Both adapters accept `--device mps` on Apple Silicon and `--limit` for a short run.

Score a complete run with the original parser:

```sh
python3 demo/evaluation/score_responses.py \
  --responses /tmp/sophontic-responses.jsonl \
  --model-id sophontic-geometric-reasoning-124m --run-id local-reproduction \
  --output /tmp/sophontic-pair-results.jsonl
```

The scripts resolve their runtime beside their own file and can be called from another working directory. The checkpoint argument accepts the downloaded file directly. No training, optimizer, or resume state is needed for inference.

## MLX inference

The foundation COCONUT and terminal CoT conditions use the historical Apple Silicon MLX evaluator. Installation and commands are in [mlx/README.md](mlx/README.md).

## Reproduction checks

The dataset verification covers every archived pair result and displayed answer. Runtime smoke checks compare fresh deterministic outputs with the archived strings for one pair from each of the 60 level/family cells. Their reports are in [demo/provenance](../provenance/). These runtime checks are representative reproductions; the complete recorded evaluation remains in [demo/data](../data/README.md).

For example:

```sh
.venv-pytorch/bin/python demo/models/pytorch/smoke.py \
  --condition sophontic --device cpu \
  --checkpoint demo/models/weights/sophontic-reasoner-phase4b-step1000.safetensors \
  --report /tmp/sophontic-smoke.json
```

These packages preserve the original tensor files without conversion. Auxiliary training heads and optimizer state are not required by the displayed inference conditions.
