# Attribution and Data Licenses

Perturbation Paradigm evaluation code is separate from external upstream benchmark data. Pair artifacts derived from an external benchmark retain that benchmark's upstream license and citation requirements.

Sophontic's original evaluation code is licensed under the **BSD 3-Clause License with Explicit Patent Reservation** (`LICENSE`), and independently generated Sophontic `MiniBench` examples and documentation are licensed under **CC-BY-4.0** (`../../LICENSE`). Part III of the [release license](../../LICENSE) covers the frozen Arena records. Neither code nor documentation licenses relicense external benchmark-derived data artifacts.

## External Adapter Sources

| Surface | Upstream source | Upstream Dataset License | Citation key used in records |
| --- | --- | --- | --- |
| ProsQA | `facebookresearch/coconut` ProsQA data | MIT | `hao2024coconut` |
| ProntoQA | `asaparov/prontoqa` | Apache-2.0 (upstream dataset) | `saparov-he-2023-prontoqa` |
| RuleTaker adapter | RuleTaker / `tasksource/ruletaker`-style fact-flip rows | Apache-2.0 (upstream dataset) | `clark2020ruletaker` |

## Release Boundary

Release artifacts carry per-surface license metadata in every `PairRecord.source` block and in every manifest. Mixed-license benchmark modules remain visibly separated; see [`../../ATTRIBUTION.md`](../../ATTRIBUTION.md) for the complete repository attribution table.
