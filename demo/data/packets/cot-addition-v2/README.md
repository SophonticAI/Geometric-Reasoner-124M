# Textual chain-of-thought control

A 124M GPT-2 model trained with written chain-of-thought answered both versions correctly on **739 of 3,000 MiniBench pairs (24.63%)** at its terminal checkpoint. This is one of four local conditions evaluated across the same six task families and levels L1–L10. Each original and changed puzzle was presented independently.

The common parser used across conditions gives the reported 739 strict flips. An earlier parser read two of the 6,000 individual answers differently and gave 740 strict flips. The [result summary](result-summary.json) records both scores and the breakdown by level and task family.

The [checkpoint table](WHAT_THE_COT_TRAJECTORY_SHOWS.md) covers four points from the same run. The highest recorded score was 1,251 of 3,000 pairs at update 750. The terminal checkpoint at update 1,000 supplies this packet’s 3,000 pair results and 6,000 answer events. Earlier checkpoints are represented by [summary counts](trajectory-summary.json).

## Data reuse

Sophontic grants permission, to the extent of its rights, to download, copy locally, inspect and display the frozen MiniBench puzzles, answer keys and recorded model outputs for Arena playback and evaluation. Anyone may check the scores, reproduce the analysis and publish aggregate results. Cite Michels, MiniBench, and identify the packet or release used.

Separate written permission from Sophontic is required to use these records, or training examples derived from them, for model training, fine-tuning, reinforcement learning or distillation, or to redistribute the records as a standalone commercial dataset. Third-party rights, earlier valid grants, and uses permitted by law remain in effect. For other reuse or redistribution, contact Sophontic at https://sophontic.ai/#contact.
