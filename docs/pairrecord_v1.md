# PairRecord/v1

`PairRecord/v1` is the public data contract for perturbation-pair evaluation.

Each row is one paired evaluation item:

- `original` — the original prompt and canonical answer.
- `perturbed` — the perturbed prompt and canonical answer.
- `expected_behavior` — either `flip` or `hold`.
- `answer_contract` — closed label set and optional surface forms for parsing free-text predictions.
- `source` — benchmark name, source item id, license, citation key, and source artifact hash.
- `validation` — stable hashes for the original source record and perturbation construction.
- `ext` — optional eval-specific metadata, with every key namespaced as `x-*`.

Unknown top-level fields are rejected. Unscoped `ext` keys are rejected. This keeps public artifacts narrow and prevents accidental leakage of unrelated benchmark-governance or training metadata.

## Expected Behavior

`flip` pairs require `original.answer != perturbed.answer`.

Use these for load-bearing perturbations: the edited fact should change the correct answer.

`hold` pairs require `original.answer == perturbed.answer`.

Use these for controls: the edited fact should not change the correct answer.

## Answer Contracts

Supported contract kinds:

- `boolean` — exactly two labels, usually `True` and `False`.
- `choice_2` — exactly two labels, used when labels are example-local.
- `choice_k` — two or more labels.

`surface_forms` maps canonical labels to parseable aliases. Scoring uses the answer contract to parse model generations into canonical labels or abstentions.

## Metrics

The scorer reports:

- `strict_flip_rate` for `flip` families only.
- `hold_success_rate` for `hold` families only.
- `spurious_change_rate` and `spurious_flip_rate` for controls.
- Original-side and perturbed-side accuracy.
- Abstention count.

Controls never count toward strict flip rate. Flip families never count toward hold success.

The current MiniBench demo uses only `flip` rows. Generic `hold` support remains
available for separately labelled auxiliary studies.

## Manifests

Build manifests sit beside artifact JSONL files. They carry:

- source path and source SHA256,
- artifact or shard SHA256,
- split/family counts,
- negative-control report references.

Negative-control reports are run-level evidence and belong in manifests, not in `PairRecord` rows.

Bounded reports must state their sampling contract. The release-core vanilla GPT-2 reports use `max_pairs=200`, `sample_strategy=family`, `sample_seed=17`, and `source_pair_count` in both the report and manifest entry.
