# Recorded comparison data

Each of the four local 124M conditions answered **3,000 MiniBench pairs across L1–L10**. Each level contains 300 pairs, balanced across six task families. Each of the ten API models answered **only the 300 L10 pairs**. For comparisons between the two groups, select the local L10 results and join on the same pair IDs.

| Local condition | Successful pairs / 3,000 | Strict flip rate |
| --- | ---: | ---: |
| Vanilla GPT-2, format-rescued | 31 | 1.03% |
| Textual chain-of-thought, terminal checkpoint | 739 | 24.63% |
| Sophontic’s MiniBench adaptation of COCONUT | 1,814 | 60.47% |
| Sophontic Reasoner | 3,000 | 100% |

A successful pair requires correct answers to both the original and the changed puzzle. Each displayed gemstone represents one answer; its colour follows that answer's `correct` field. The [API results](packets/api-scale-l10-v2/results-summary.json) give the ten model scores on L10.

The repository stores one copy of `test-curriculum.jsonl`. The [index](index.json) maps the files in all four packets to their repository locations and records their packaged hashes. The [import record](../provenance/imports.json) retains the original source names and hashes. Each release packet uses its directory name as its manifest identifier. The model and run IDs identify the original measurements.

To export the standalone folders for the Arena, run from the repository root:

```sh
python3 demo/evaluation/export_packets.py --output demo/exported-packets
```

Each exported folder then contains its own curriculum and can be checked with `shasum -a 256 -c SHA256SUMS.txt`. The `SHA256SUMS.txt` files inside the stored packet folders describe these reconstructed standalone packets.

Open the directory containing all four packets in the Arena. The [chain-of-thought checkpoint table](packets/cot-addition-v2/WHAT_THE_COT_TRAJECTORY_SHOWS.md) gives the four retained scores. Individual answer events in that packet come from the terminal checkpoint.

The packets contain puzzle text, gold answers and recorded model outputs. The evaluation code carries its own [license](../evaluation/LICENSE).

## Data reuse

Part III of the [release license](../../LICENSE) covers the frozen curriculum, answers and recorded results. The same terms travel with each exported packet.

Sophontic grants permission, to the extent of its rights, to download, copy locally, inspect and display the frozen MiniBench puzzles, answer keys and recorded model outputs for Arena playback and evaluation. Anyone may check the scores, reproduce the analysis and publish aggregate results. Cite Michels, MiniBench, and identify the packet or release used.

Separate written permission from Sophontic is required to use these records, or training examples derived from them, for model training, fine-tuning, reinforcement learning or distillation, or to redistribute the records as a standalone commercial dataset. Third-party rights, earlier valid grants, and uses permitted by law remain in effect. For other reuse or redistribution, contact Sophontic at https://sophontic.ai/#contact.
