# Sophontic’s MiniBench adaptation of COCONUT

Sophontic applied the COCONUT method to a GPT-2 model for this MiniBench comparison. It answered both independently presented versions correctly on **1,814 of 3,000 puzzle pairs (60.47%)**. The result describes this checkpoint on MiniBench. The upstream COCONUT experiments used their own tasks.

The local comparison includes four conditions on levels L1–L10: Vanilla GPT-2, textual chain-of-thought, Sophontic’s MiniBench adaptation of COCONUT, and the Sophontic Geometric Reasoner. All four used the same 3,000 pairs.

The [result summary](result-summary.json) breaks down this condition by level and task family. `answer-events.jsonl` records 6,000 individual answers and `pair-results.jsonl` joins them into 3,000 scored pairs. The [manifest](packet-manifest.json) identifies the run and the shared curriculum hash.

## Data reuse

Sophontic grants permission, to the extent of its rights, to download, copy locally, inspect and display the frozen MiniBench puzzles, answer keys and recorded model outputs for Arena playback and evaluation. Anyone may check the scores, reproduce the analysis and publish aggregate results. Cite Michels, MiniBench, and identify the packet or release used.

Separate written permission from Sophontic is required to use these records, or training examples derived from them, for model training, fine-tuning, reinforcement learning or distillation, or to redistribute the records as a standalone commercial dataset. Third-party rights, earlier valid grants, and uses permitted by law remain in effect. For other reuse or redistribution, contact Sophontic at https://sophontic.ai/#contact.
