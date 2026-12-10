# Attribution, Upstream Models, and External Benchmark Licenses

Sophontic's original manuscripts, schemas, evaluation code (`perturbation_paradigm`), `QSD`-backed synthetic curriculum generators (`qsd_generators`), and released `124M` checkpoints are governed by Parts I and II of the release license (`CC-BY-4.0` + `BSD-3-Clause with Explicit Patent Reservation`; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

That license does **not** relicense third-party base models or external public benchmark datasets consumed by optional adapter commands. Pair artifacts derived from an external public benchmark retain that benchmark's upstream license and citation requirements in every `PairRecord.source` block and build manifest.

## Upstream Base Model & Runtime Components

| Component | Upstream Source | Upstream License | Notice Location |
| :--- | :--- | :--- | :--- |
| OpenAI GPT-2 (`124M` base snapshot `607a30d7...`) | `openai-community/gpt2` (Radford et al., 2019) | Modified MIT | [`demo/models/GPT2-LICENSE`](demo/models/GPT2-LICENSE), [`demo/models/mlx/LICENSE-MIT-GPT2`](demo/models/mlx/LICENSE-MIT-GPT2) |
| Historical MLX COCONUT Evaluator | `autoresearch-mlx` frozen runtime | MIT | [`demo/models/mlx/LICENSE-MIT-AUTORESEARCH`](demo/models/mlx/LICENSE-MIT-AUTORESEARCH) |
| Godot Engine (`4.7.2` runtime target for Arena) | Godot Engine contributors (`https://godotengine.org/license/`) | MIT (not bundled in source tree) | [`demo/arena/THIRD_PARTY_NOTICES.md`](demo/arena/THIRD_PARTY_NOTICES.md) |
| COCONUT Latent-Thought Predecessor | Hao et al. (2024), *Training Large Language Models to Reason in a Continuous Latent Space* | Cited methodology | Cited in manuscripts & [`demo/models/NOTICE.md`](demo/models/NOTICE.md) |

## Upstream Public Benchmark Surfaces (Adapter & Protocol Citations)

| Surface / Family | Upstream Source & Citation | Upstream Dataset License | Role in This Repository |
| :--- | :--- | :--- | :--- |
| **MiniBench** (`ConvergeMini`, `DivergeMini`, `SocialBenchMini`) | Sophontic synthetic benchmark (`qsd_generators.minibench`) | CC BY 4.0 for independently generated data, Part III for frozen Arena records, Part II for the generator | Native synthetic curriculum & `3,000`-pair demo (`demo/data/curriculum/test-curriculum.jsonl`) |
| **ProsQA** | `facebookresearch/coconut` (`hao2024coconut`) | MIT | Optional external adapter in `perturbation_paradigm.prosqa` |
| **ProntoQA** | `asaparov/prontoqa` (`saparov-he-2023-prontoqa`) | Apache-2.0 (upstream dataset) | Optional external adapter in `perturbation_paradigm.prontoqa` |
| **RuleTaker** | `tasksource/ruletaker` (Clark et al., 2020, `clark2020ruletaker`) | Apache-2.0 (upstream dataset) | External adapter in `perturbation_paradigm.ruletaker` + de-novo `QSD` Horn generator in `qsd_generators.staged.horn_cwa_owa` |
| **ProofWriter** | Tafjord et al. (2021), *ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language* | CC-BY-4.0 / AllenAI terms | Protocol in Papers 11 & 14 + de-novo `QSD` Stratified-NAF / OWA generator in `qsd_generators.staged.horn_cwa_owa` |
| **CLUTRR** | Sinha et al. (2019), *CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text* | CC-BY-NC-4.0 (upstream dataset) | Protocol in Papers 11 & 14 + de-novo `QSD` strict-uniqueness & deranged-codebook generator in `qsd_generators.staged.relational_kinship` (zero upstream prose copied) |
| **LogiQA** | Liu et al. (2020), *LogiQA: A Challenge Dataset for Machine Reading Comprehension with Logical Reasoning* | Public research benchmark | Coverage-gated protocol in Paper 12 + de-novo `QSD` conditional/contrapositive/case-split MCQ generator in `qsd_generators.staged.conditional_argument` |
| **BoolQ** | Clark et al. (2019), *BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions* | CC-BY-SA-3.0 (upstream Wikipedia passages) | Counterfactual protocol in Paper 13 + support-span flip & lexical-neutrality validator in `qsd_generators.staged.passage_counterfactual` |

## Earlier distributions

The Arena viewer retains its original [MIT license](demo/arena/LICENSE). The evaluation and model packaging previously carried [Apache 2.0](demo/prior-notices/Apache-2.0.txt) and the evaluation package carried this [notice](demo/prior-notices/evaluation-NOTICE.txt). Recipients retain permissions already granted for those materials. Part II describes this edition's grant for Sophontic contributions. Third-party materials retain their own terms.
