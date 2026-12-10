# Vanilla GPT-2 and the Sophontic Geometric Reasoner

These two 124M models answered the same 3,000 MiniBench puzzle pairs across levels L1–L10. Each pair changes one fact that reverses the correct answer. The two versions were presented independently. A strict flip counts when the model answers both correctly.

| Model | Strict flips | Rate |
| --- | ---: | ---: |
| Vanilla GPT-2 with a True/False choice | 31 / 3,000 | 1.03% |
| Sophontic Geometric Reasoner | 3,000 / 3,000 | 100.00% |

For Vanilla GPT-2, requiring a True/False choice made every answer readable. Both scoring runs recorded 31 successful pairs. The [formatting check](A_FAIR_CHECK_FOR_VANILLA.md) gives the answer-level results.

This is the baseline packet in the four-condition local comparison. The two companion packets contain the textual chain-of-thought control and Sophontic’s MiniBench adaptation of COCONUT. A separate API comparison covers the 300 L10 pairs.

`pair-results.jsonl` contains one scored record per model and pair. `answer-events.jsonl` contains the 12,000 individual answers displayed by the Arena. The [manifest](preview-manifest.json) identifies both runs and records the file hashes.

## Data reuse

Sophontic grants permission, to the extent of its rights, to download, copy locally, inspect and display the frozen MiniBench puzzles, answer keys and recorded model outputs for Arena playback and evaluation. Anyone may check the scores, reproduce the analysis and publish aggregate results. Cite Michels, MiniBench, and identify the packet or release used.

Separate written permission from Sophontic is required to use these records, or training examples derived from them, for model training, fine-tuning, reinforcement learning or distillation, or to redistribute the records as a standalone commercial dataset. Third-party rights, earlier valid grants, and uses permitted by law remain in effect. For other reuse or redistribution, contact Sophontic at https://sophontic.ai/#contact.
