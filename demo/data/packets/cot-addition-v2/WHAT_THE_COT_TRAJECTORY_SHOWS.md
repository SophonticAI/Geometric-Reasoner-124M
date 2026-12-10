# MiniBench scores across four chain-of-thought checkpoints

These four checkpoints come from one continuous GPT-2 training run. Each 250-update interval included all six task families and all ten difficulty levels. At each checkpoint the model was evaluated on the same 3,000 puzzle pairs. Each family contributed 500 pairs. Family percentages below count pairs answered correctly on both sides.

| Checkpoint | Strict flips | C1 | C2 | C4 | D1 | D2 | D3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 1,140/3,000 (38.00%) | 37.80% | 41.20% | 58.20% | 40.80% | 8.20% | 41.80% |
| 500 | 724/3,000 (24.13%) | 39.60% | 47.20% | 12.40% | 22.80% | 7.20% | 15.60% |
| 750 | 1,251/3,000 (41.70%) | 65.80% | 72.80% | 0.00% | 59.60% | 6.80% | 45.20% |
| 1000 | 739/3,000 (24.63%) | 42.60% | 44.60% | 0.00% | 38.00% | 3.20% | 19.40% |

C1 follows an is-a chain. C2 follows a chain through a property. C4 composes a transitive relation. D1 selects the required branch, D2 resolves competing chains, and D3 searches across branches.

The overall score peaked among the four retained checkpoints at update 750 and fell by 512 successful pairs by update 1,000, a decline of 17.07 percentage points. C4 followed a different trajectory. It fell from 291 of 500 at update 250 to zero at update 750, even though the model saw another 1,366 C4 training examples. Over the same interval, C1, C2, D1 and D3 improved.

The opposing movements are consistent with interference between tasks during joint training. These checkpoints show when the scores changed. Identifying the cause would require an experiment that varies the proposed cause. Sophontic’s 3,000 of 3,000 is a separate endpoint measurement on these puzzles. The [machine-readable trajectory](trajectory-summary.json) gives the checkpoint counts and changes by family.
