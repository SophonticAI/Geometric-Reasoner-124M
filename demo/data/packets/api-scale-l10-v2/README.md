# Ten API models on MiniBench L10

Each API model answered the **300 L10 pairs** in the shared MiniBench curriculum, covering 50 pairs in each of six task families. The four local 124M conditions each answered **3,000 pairs across L1–L10**. For a comparison on the same puzzles, select the local models’ L10 results and match the 300 pair IDs. Model architectures, training, and inference settings also differ across the API panel.

Each API model received 600 separate requests, one per puzzle side. Each request contained a single puzzle without its counterpart, a conversation history, or an answer key. Scoring joined the two independently produced answers afterward. A strict flip requires correct answers to both versions.

The [protocol](api-scale-comparison.json) identifies the ten models and their invocation settings. The [results](results-summary.json) give overall and per-family scores for each model. For example, GPT-6 Astra answered both sides correctly on 250 of 300 pairs (83.33%). It scored 50 of 50 in five families and zero of 50 in D2, with zero answer-format failures.

`answer-events.jsonl` contains 6,000 individual answers across the panel. `pair-results.jsonl` contains 3,000 scored model–pair records. The [request audit](instance-separation-audit.json) records how independently the puzzle sides were presented.

## Data reuse

Sophontic grants permission, to the extent of its rights, to download, copy locally, inspect and display the frozen MiniBench puzzles, answer keys and recorded model outputs for Arena playback and evaluation. Anyone may check the scores, reproduce the analysis and publish aggregate results. Cite Michels, MiniBench, and identify the packet or release used.

Separate written permission from Sophontic is required to use these records, or training examples derived from them, for model training, fine-tuning, reinforcement learning or distillation, or to redistribute the records as a standalone commercial dataset. Third-party rights, earlier valid grants, and uses permitted by law remain in effect. For other reuse or redistribution, contact Sophontic at https://sophontic.ai/#contact.
