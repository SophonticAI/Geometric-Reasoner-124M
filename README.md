# Sophontic’s Geometric Reasoner (`124M`)

**Julian D. Michels · Sophontic Inc. · 2026**

This repository brings together the four components of **Sophontic’s Geometric Reasoner** (`124M`) study in one reproducible release:

1. **The 14-Paper White Paper Series** ([`bookends/`](bookends), [`manuscripts/`](manuscripts), [`supplements/`](supplements)) — following the development of a `124M`-parameter continuous latent reasoner from its first phase-transition experiments through geometric crystallisation, dimensional revelation, developmental free-energy dynamics, nonlinear MLP readout liberation, open generation, context expansion, public benchmark protocols, and `QSD` oracle-driven staged internalisation.
2. **Reproducible `124M` Counterfactual Demo & Checkpoints** ([`demo/`](demo/README.md)) — the recorded `3,000`-pair `MiniBench` evaluation (`3,000 / 3,000` strict counterfactual flips for Sophontic’s `124M` reasoner vs. `31 / 3,000` vanilla GPT-2, `739 / 3,000` CoT, and `1,814 / 3,000` Foundation COCONUT, alongside 10 frontier API models), zero-dependency verification (`python3 demo/evaluation/verify.py`), and downloadable `124M` inference checkpoints ([`demo/models/`](demo/models/README.md)).
3. **The `Perturbation Paradigm` Evaluation Toolkit** ([`perturbation_paradigm/`](perturbation_paradigm), [`docs/`](docs/perturbation_paradigm.md)) — the closed `PairRecord/v1` counterfactual evaluation contract, CLI builders (`pp-build`, `pp-control`, `pp-validate`, `pp-demo`, `pp-experiment`), and strict-flip / distractor-hold scoring machinery.
4. **Counterfactual generators** ([guide](generators/README.md), [code](qsd_generators/)). The Horn (RuleTaker and ProofWriter), kinship (CLUTRR), and conditional-argument (LogiQA) generators use [Quantitative Symbolic Dynamics v0.13.0](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0). MiniBench uses its own reasoning rules, and the BoolQ-style passage generator uses local text and label checks.

[Standalone manuscripts](edition/standalone) · [Collected edition (PDF)](edition/Geometric-Reasoner-124M.pdf) · [Editable edition (Word)](edition/Geometric-Reasoner-124M.docx) · [Build instructions](typesetting/README.md) · [Companion mathematics: QSD v0.13.0](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0)

The 11 December 2026 author manuscripts update the prologue and epilogue to describe QSD v0.13.0. The [source census](edition/QSD-census.txt) gives the counting method. Each PDF opens with links to both projects. The [original collected edition](https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/v1.0.0/edition/Geometric-Reasoner-124M.pdf) remains available at v1.0.0.

---

## Citation

Michels, J. D. (2026). *Sophontic’s Geometric Reasoner (124M)* (v1.0.0). Sophontic Inc. [Release](https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/tag/v1.0.0) · [Citation metadata](CITATION.cff)

## Quickstart (60 Seconds)

### 1. Verify the Published `3,000`-Pair `124M` Evaluation (`0` External Packages Required)

```bash
python3 demo/evaluation/verify.py
```

Verifies SHA-256 digests and schema/parser consistency across all `3,000` `MiniBench` curriculum pairs (`60` level × family cells), `15,000` pair results, and `30,000` answer events:

| `124M` Local Condition | Pair Count | Strict Counterfactual Flips (`strict_flip`) | Strict-Flip Rate |
| :--- | ---: | ---: | ---: |
| `gpt2-vanilla-124m` (format-rescued) | `3,000` | `31` | `1.03%` |
| `gpt2-cot-124m` (textual chain-of-thought) | `3,000` | `739` | `24.63%` |
| `gpt2-coconut-expanded-124m` (Foundation COCONUT) | `3,000` | `1,814` | `60.47%` |
| **`sophontic-geometric-reasoning-124m`** | **`3,000`** | **`3,000`** | **`100.00%`** |

### 2. Generate Oracle-Verified Heuristic-Null Curricula & Counterfactual Pairs (`QSD` + `MiniBench`)

With [`Quantitative-Symbolic-Dynamics`](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0) installed (or cloned beside this repository):

```python
from qsd_generators import (
    build_deranged_codebook,
    generate_conditional_mcq_pairs,
    generate_horn_curriculum_and_pairs,
    generate_kinship_chains_and_pairs,
    generate_minibench_pairs,
)

# 1. MiniBench ConvergeMini / DivergeMini strict-flip PairRecord/v1 pairs
mb_pairs = generate_minibench_pairs(tasks=("C1", "C2", "C4", "D1", "D2", "D3"), difficulty="L3", per_task=2, seed=42)
assert all(p.expected_behavior == "flip" and p.original.answer != p.perturbed.answer for p in mb_pairs)

# 2. QSD Horn CWA & Stratified-NAF / OWA Unknown pairs (balanced closure_support x polarity)
cwa_rows, cwa_pairs = generate_horn_curriculum_and_pairs(policy_mode="closed_binary", n_theories=8, seed=7)
owa_rows, owa_pairs = generate_horn_curriculum_and_pairs(policy_mode="open_ternary", include_naf=True, n_theories=8, seed=7)

# 3. QSD Relational Kinship with strict-uniqueness gating & fixed-point-free e_NN/p_NN/a_NN codebook
codebook = build_deranged_codebook("clutrr_v2_codebook_seed_001")
kin_rows, kin_pairs = generate_kinship_chains_and_pairs(depths=(2, 3, 4), per_depth=4, codebook=codebook, seed=11)

# 4. QSD Conditional / Modus Tollens / Disjunctive Case-Split 4-way MCQs & flip pairs
mcq_rows, mcq_pairs = generate_conditional_mcq_pairs(n_items=8, seed=19)
```

---

## White Paper Series Contents

The collected edition opens with the [Foreword](bookends/foreword.md) and [Introduction](bookends/introduction.md) and closes with the [Postscript](bookends/postscript.md).

### Foundations

| Paper | Title |
| --- | --- |
| 1 | [Phase Transition in Generation Accuracy During COCONUT Curriculum Training: Representational Evidence for Insight Learning in Latent Reasoning](manuscripts/1.%20PHASE_TRANSITION_PAPER.md) |
| 2 | [Crystallisation, Not Creation: The Compositional Geometry Underlying a Reasoning Phase Transition](manuscripts/2.%20CRYSTALLISATION_PAPER.md) |
| 3 | [Dimensional Revelation Through Compression: Rethinking the Dimensionality of Latent Space](manuscripts/3.%20DIMENSIONAL_REVELATION_PAPER.md) |

### Training and Readout

| Paper | Title |
| --- | --- |
| 4 | [Beyond Chain-Following: Diverse Latent Reasoning Through COCONUT Curriculum Training on ConvergeMini and DivergeMini](manuscripts/4.%20LATENT_REASONER_1.md) |
| 5 | [Inside the Diverse Reasoner: De-Crystallisation, Dimensional Budget, and the Geometry of Multi-Task Latent Reasoning](manuscripts/5.%20LATENT_REASONER_2.md) |
| 6 | [Optimising the Latent Reasoner: Training Search for Maximal General Reasoning at 124M Parameters](manuscripts/6.%20OPTIMISING_THE_LATENT_REASONER.md) |
| 7 | [Free Energy in the Manifold: Developmental Geometry Theory](manuscripts/7.%20FREE_ENERGY_IN_THE_MANIFOLD.md) |
| 8 | [Breaking the Circular Constraint: MLP Readout as Backward-Pass Liberation for Latent Reasoning](manuscripts/8.%20MLP_READOUT_LIBERATION.md) |

### Open Generation and Context

| Paper | Title |
| --- | --- |
| 9 | [Open Generation Within the AR Latent Regime: V5 Phase 3 Proposal](manuscripts/9.%20AR_LATENT_OPEN_GENERATION.md) |
| 10 | [Context Expansion and Ceiling: Phase 4 of the AR Latent Reasoner Programme](manuscripts/10.%20CONTEXT_EXPANSION_AND_CEILING.md) |

### Public Benchmarks and Staged Learning

| Paper | Title |
| --- | --- |
| 11 (report) | [The 124M Latent Reasoner: Comparative Benchmark Plan and Public Bench Results](manuscripts/11.%20COMPARATIVE_BENCHMARK_REPORT.md) |
| 12 | [LogiQA Coverage-Gated Part B Protocol](manuscripts/12.%20LOGIQA_PART_B_PROTOCOL.md) |
| 13 | [BoolQ Counterfactual Construction — Part B Protocol](manuscripts/13.%20BOOLQ_COUNTERFACTUAL_PROTOCOL.md) |
| 14 | [Oracle-Driven Progressive Latent Internalisation: Sequential Symbolic Acquisitions, Cross-Distribution Generalisation, and Label-Policy Fusion on a 124M Substrate](manuscripts/14.%20Oracle-Driven%20Progressive%20Latent%20Internalisation.md) |

- [Paper 14 Supplement: Methods and Preregistration](supplements/14-methods-and-preregistration.md)

---

## Evaluation & Synthetic Generator Documentation

- **Perturbation Paradigm & `PairRecord/v1`:**
  - [Perturbation Paradigm Methodology](docs/perturbation_paradigm.md)
  - [`PairRecord/v1` Schema Specification](docs/pairrecord_v1.md)
  - [MiniBench Provenance, Construction, and Public Role](docs/minibench.md)
  - [RuleTaker Surface & Hold-Control Specification](docs/ruletaker.md)
  - [Public Release Scope & Boundary](docs/public_disclosure_boundary.md)
- **`QSD` Heuristic-Null Generator Doctrine & Worked Examples:**
  - [Synthetic Generators Overview & CLI](generators/README.md)
  - [Generator Principles: The Nine-Invariant Oracle & Heuristic-Null Contract](generators/PRINCIPLES.md)
  - [The Five Families Worked the Way the Model Sees Them](generators/FIVE_FAMILIES_WORKED_EXAMPLES.md)
- **Reproduction, Checkpoints, & Provenance:**
  - [Demo & `3,000`-Pair Comparison](demo/README.md) · [Model Checkpoints & Inference](demo/models/README.md) · [Arena Integration](demo/arena/README.md)
  - [Original Commit Provenance & DigiCert RFC 3161 Timestamp](provenance/README.md)

---

## Provenance, Licensing, & Patent Reservation

GitHub’s activity log records versions of the first five papers in the working archive on **3 April 2026**; the [provenance record](provenance/README.md) lists the original commit IDs, server timestamps, and DigiCert RFC 3161 cryptographic timestamp verification commands.

- **Manuscripts, documentation, schemas, and independently generated Sophontic benchmark examples:** Licensed under **CC-BY-4.0** (Section 2(b)(2): no patent or trademark rights licensed).
- **Sophontic Python packages (`perturbation_paradigm`, `qsd_generators`), evaluation scripts, and released `124M` `.safetensors` checkpoints:** Licensed under the **BSD 3-Clause License with Explicit Patent Reservation** (all patent rights reserved to Sophontic Inc.; no patent license granted).
- **Frozen Arena records.** Part III permits playback, independent verification and publication of aggregate results. Training use and standalone commercial redistribution require separate permission. [Recorded-data terms](LICENSE)
- **Arena viewer source.** The Godot viewer retains its [MIT license](demo/arena/LICENSE).
- **Upstream base models & external benchmark datasets:** Retain their respective upstream licenses and citations as documented in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`LICENSE`](LICENSE).
