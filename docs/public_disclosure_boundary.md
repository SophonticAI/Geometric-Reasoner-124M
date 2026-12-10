# Public Release Scope & Boundary

This repository brings together the published *Sophontic's Geometric Reasoner* `124M` monograph series, the `Perturbation Paradigm` counterfactual evaluation toolkit (`PairRecord/v1`), the `QSD`-backed heuristic-null synthetic curriculum generators, and the reproducible `124M` evaluation data and checkpoints.

## Included in This Public Repository

1. **The 14-Paper `124M` Research Series** ([`bookends/`](../bookends), [`manuscripts/`](../manuscripts), [`supplements/`](../supplements)):
   - Developmental geometry, phase-transition crystallisation, dimensional revelation, free-energy manifold dynamics, nonlinear MLP readout liberation, open generation, context expansion, comparative benchmarks, and staged `QSD` oracle-driven internalisation on a `124M` autoregressive latent-thought substrate.
2. **Counterfactual Evaluation (`Perturbation Paradigm`, `PairRecord/v1`)** ([`perturbation_paradigm/`](../perturbation_paradigm), [`demo/`](../demo)):
   - Strict counterfactual sensitivity (`strict_flip`: flip when a load-bearing premise flips, hold when distractors change), recorded `3,000`-pair `MiniBench` evaluation across four `124M` conditions and ten frontier API models, and inference-only checkpoint packages.
3. **`QSD`-Backed Heuristic-Null & Counterfactual Synthetic Generators** ([`generators/`](../generators), [`qsd_generators/`](../qsd_generators)):
   - `MiniBench` (`ConvergeMini` C1–C4, `DivergeMini` D1–D3, `SocialBenchMini`) and de-novo staged curriculum / counterfactual-pair generators for Horn CWA/OWA (`RuleTaker` / `ProofWriter`), strict-uniqueness + deranged-codebook relational chains (`CLUTRR`), conditional/contrapositive/case-split MCQs (`LogiQA`), and passage-support counterfactual audits (`BoolQ`), with the Horn, kinship, and conditional-argument generators using the [QSD v0.13.0 kernel](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0). The [generator guide](../generators/README.md) identifies the checks used by each module.

## Excluded by Design

- Private post-`124M` Sophontic architectures, continuous dynamical substrates, and internal research runtimes beyond the `124M` study reported in Papers 1–14;
- Proprietary corpus-shaping / naturalization search engines and internal training cluster runbooks;
- Optimizer states, training resume checkpoints, and machine-local filesystem paths.

All Sophontic manuscripts, schemas, and independently generated synthetic benchmark records are licensed under **CC-BY-4.0** (no patent license granted), and all Sophontic Python code, generators, and released checkpoints are licensed under the **BSD 3-Clause License with Explicit Patent Reservation** (all patent rights reserved to Sophontic Inc.; see [`../LICENSE`](../LICENSE)).

Part III of the [release license](../LICENSE) covers the frozen Arena records and their exported copies.
