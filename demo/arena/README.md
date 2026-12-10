# Sophontic Perturbation Arena

An offline Godot application for playing back recorded MiniBench perturbation experiments as two-jar gemstone comparisons. The Arena performs no model inference and makes no network requests.

## Requirements

- Godot **4.7.2 stable**, official build `ed1daf0bf`
- Python 3, only for verifying and exporting the repository's published experiment packets

## Prepare the experiment packets

From the root of the `Geometric-Reasoner-124M` repository:

```sh
python3 demo/evaluation/verify.py
python3 demo/evaluation/export_packets.py --output demo/exported-packets
```

The Arena discovers the required packets from their internal manifests. Packet directory names are not significant and may be changed. It supports both the repository's deduplicated `demo/data/packets` layout, which shares `demo/data/curriculum/test-curriculum.jsonl`, and the self-contained `demo/exported-packets` layout produced by the exporter.

The selected folder must contain exactly one compatible packet for each role:

- Vanilla GPT-2 plus Sophontic 124M
- GPT-2 with textual chain-of-thought training
- Sophontic’s MiniBench adaptation of COCONUT (GPT-2)
- The ten-model L10 API scale reference, including GPT-6 Astra

The data remains outside the Godot project. Do not commit a second edited copy under `demo/arena`.

## Run the Arena

Open `project.godot` in Godot 4.7.2, or from this directory run:

```sh
godot --path .
```

On macOS with the standard application install:

```sh
/Applications/Godot.app/Contents/MacOS/Godot --path .
```

At the opening screen, select either `demo/data/packets` directly or the generated `demo/exported-packets` directory.

## Validate the integrated data

From `demo/arena`:

```sh
godot --headless --path . --script res://tests/validate_packets.gd -- ../exported-packets
```

The validator checks packet fingerprints, schemas, curriculum binding, pair-result mathematics, four local model conditions, ten API models, Astra's presence, and the published local strict-flip totals:

| Condition | Strict flips |
| --- | ---: |
| Vanilla GPT-2 124M | 31 / 3,000 |
| GPT-2 CoT 124M | 739 / 3,000 |
| Sophontic’s MiniBench adaptation of COCONUT | 1,814 / 3,000 |
| Sophontic 124M | 3,000 / 3,000 |

## Export release builds

Install the matching Godot 4.7.2 export templates first. Then run from `demo/arena`:

### macOS universal DMG

```sh
mkdir -p build/macos
godot --headless --path . --export-release "macOS" "build/macos/Sophontic Perturbation Arena.dmg"
```

### Windows x86-64

```sh
mkdir -p build/windows
godot --headless --path . --export-release "Windows Desktop" "build/windows/Sophontic Perturbation Arena.exe"
```

The `build/` directory is ignored by Git. Publish compiled applications as GitHub Release assets after validating them against freshly exported packets.

## Source layout

- `launcher.tscn` - data-folder selection and manifest discovery
- `main.tscn` - application shell and experiment inspector
- `arena.tscn` - two-jar playback arena
- `topology.tscn` - native topology visualization
- `scripts/` - application and packet-validation logic
- `assets/` - application icon and sound effects
- `tests/validate_packets.gd` - headless integration validator
- `export_presets.cfg` - macOS and Windows release presets

## Data integrity

Results are joined and checked using curriculum hash, pair ID, model ID, and the packet's unique recorded run. Original and perturbed sides remain distinct. A gemstone is awarded only when the recorded pair result reports strict-flip success; strict success requires both independently recorded answers to be correct and the answer to follow the proof-changing premise.

## Release provenance

Every compiled release must name its source commit. Immediately before building, record:

```sh
git rev-parse HEAD
```

Include that value in the GitHub Release notes together with the Godot version shown above.

## Licensing

The Arena viewer source is available under the [MIT License](LICENSE). Asset and Godot Engine (MIT) notices are recorded in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
