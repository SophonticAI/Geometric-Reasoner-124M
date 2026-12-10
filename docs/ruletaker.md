# RuleTaker Surface

RuleTaker has two public-safe construction paths:

- `pp-build ruletaker-raw`: preferred release surface, generated directly from raw `tasksource/ruletaker` rows.
- `pp-build ruletaker`: converter for canonical fact-flip pair rows, retained for provenance and comparison with the original fact-flip-only surface.

## Raw-Source Surface

Command shape:

```bash
pp-build ruletaker-raw --hf-dataset tasksource/ruletaker --hf-split test \
  --hf-revision a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f \
  --split test --max-holds-per-cell 1000 --shard-size 20000 \
  --output ruletaker/pairs/ruletaker_raw_test_pairrecord_v1.jsonl \
  --manifest ruletaker/pairs/ruletaker_raw_test_pairrecord_v1.manifest.json
```

The raw builder uses a local eval-only symbolic parser/oracle over RuleTaker's templated facts and rules. For each parsed fact, it toggles the fact's negation and re-queries the closed-world binary answer:

- `fact_flip`: the answer changes, so `expected_behavior="flip"`.
- `fact_hold`: the answer does not change, so `expected_behavior="hold"`.

Current raw-source artifact:

- `ruletaker/pairs/ruletaker_raw_test_pairrecord_v1.*.jsonl`
- 96,383 total pairs: 84,383 `fact_flip`, 12,000 `fact_hold`.
- Hold controls are capped at 1,000 per config x original-answer cell to prevent non-load-bearing perturbations from swamping the surface.
- Source descriptor: `hf://tasksource/ruletaker/test@a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f`
- Source content hash in manifest: `sha256:45ee34c45a2d4ad13513326171d78d4a8320ff7f9d230bc9454eb8c66f4efaea`
- Shards: five JSONL parts, each under 95 MB.
- Controls: full seeded-random control and family-balanced sampled vanilla GPT-2/MLX-LM control (`max_pairs=200`, 100 flip / 100 hold).

## Fact-Flip Converter

Input contract:

- JSONL rows with `original`, `perturbed`, `perturbation`, `source`, and `metadata` fields.
- Boolean labels `True` / `False`.
- Load-bearing fact flips only: the converted `PairRecord/v1` rows are `expected_behavior="flip"`.

Current converter artifact:

- `ruletaker/pairs/ruletaker_test_pairrecord_v1.*.jsonl`
- 84,383 pairs over the canonical test fact-flip rows.
- Source hash: `sha256:243a1c95fab72ba405084db6adb724139842d1404f485bc0ac9fce3bd111896a`
- Source descriptor in the manifest: `external/ruletaker_canonical_tasksource_test_pairs_v1.jsonl`
- Shards: five JSONL parts, each under 95 MB.
- Controls: full seeded-random control and sampled vanilla GPT-2/MLX-LM control (`max_pairs=200`) are attached in the manifest.

Both paths are public-safe and do not import private benchmark machinery. The raw-source path is the release target because it reconstructs the perturbation families from canonical source rows inside this repo.
