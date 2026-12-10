# Release-Core Artifact Set

This is the current release-core target for the eval-only kit.

## Artifacts

ProsQA:

- `prosqa_train_pairrecord_v1`: 50,184 pairs, sharded.
- `prosqa_valid_pairrecord_v1.jsonl`: 836 pairs.
- `prosqa_test_pairrecord_v1.jsonl`: 1,401 pairs.

ProntoQA:

- `prontoqa_1hop_pairrecord_v1.jsonl`: 20,000 pairs.
- `prontoqa_2hop_pairrecord_v1.jsonl`: 20,000 pairs.
- `prontoqa_3hop_pairrecord_v1.jsonl`: 20,000 pairs.
- `prontoqa_5hop_pairrecord_v1.jsonl`: 20,000 pairs.

RuleTaker:

- `ruletaker_raw_test_pairrecord_v1`: 96,383 pairs, sharded.

The older `ruletaker_test_pairrecord_v1` fact-flip-only converter artifact is retained for provenance. The raw-source RuleTaker artifact is the release target.

## Rebuild Commands

Use canonical benchmark data paths for ProsQA and ProntoQA:

```bash
pp-build prosqa --input /path/to/prosqa_train.json --split train \
  --shard-size 20000 \
  --output prosqa/pairs/prosqa_train_pairrecord_v1.jsonl \
  --manifest prosqa/pairs/prosqa_train_pairrecord_v1.manifest.json

pp-build prosqa --input /path/to/prosqa_valid.json --split valid \
  --output prosqa/pairs/prosqa_valid_pairrecord_v1.jsonl \
  --manifest prosqa/pairs/prosqa_valid_pairrecord_v1.manifest.json

pp-build prosqa --input /path/to/prosqa_test.json --split test \
  --output prosqa/pairs/prosqa_test_pairrecord_v1.jsonl \
  --manifest prosqa/pairs/prosqa_test_pairrecord_v1.manifest.json

pp-build prontoqa --input /path/to/1hop_0shot_random.json --split 1hop \
  --output prontoqa/pairs/prontoqa_1hop_pairrecord_v1.jsonl \
  --manifest prontoqa/pairs/prontoqa_1hop_pairrecord_v1.manifest.json

pp-build prontoqa --input /path/to/2hop_0shot_random.json --split 2hop \
  --output prontoqa/pairs/prontoqa_2hop_pairrecord_v1.jsonl \
  --manifest prontoqa/pairs/prontoqa_2hop_pairrecord_v1.manifest.json

pp-build prontoqa --input /path/to/3hop_0shot_random.json --split 3hop \
  --output prontoqa/pairs/prontoqa_3hop_pairrecord_v1.jsonl \
  --manifest prontoqa/pairs/prontoqa_3hop_pairrecord_v1.manifest.json

pp-build prontoqa --input /path/to/5hop_0shot_random.json --split 5hop \
  --output prontoqa/pairs/prontoqa_5hop_pairrecord_v1.jsonl \
  --manifest prontoqa/pairs/prontoqa_5hop_pairrecord_v1.manifest.json

pp-build ruletaker-raw --hf-dataset tasksource/ruletaker --hf-split test \
  --hf-revision a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f \
  --split test --max-holds-per-cell 1000 --shard-size 20000 \
  --output ruletaker/pairs/ruletaker_raw_test_pairrecord_v1.jsonl \
  --manifest ruletaker/pairs/ruletaker_raw_test_pairrecord_v1.manifest.json
```

## Control Standard

Every release-core artifact carries:

- a full seeded random control, usually `random_seed_101`;
- a vanilla GPT-2/MLX-LM control with `max_pairs=200`, `sample_strategy=family`, and `sample_seed=17`.

The GPT-2 reports are sampled by policy because full coverage is expensive and not required for the release-core artifact gate. Full GPT-2 controls remain a useful optional hardening run.
