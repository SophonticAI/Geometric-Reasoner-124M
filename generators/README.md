# Counterfactual Synthetic Generators

This directory documents the design principles and worked examples behind the synthetic curriculum and counterfactual-pair generators packaged in [`../qsd_generators/`](../qsd_generators).

The Horn entailment, relational kinship, and conditional-argument generators compute answers with the [QSD v0.13.0 Python kernel](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0). ConvergeMini and DivergeMini check answers with the [MiniBench verifier](../qsd_generators/minibench/verify.py). [SocialBenchMini](../qsd_generators/minibench/social.py) derives answers from its own scenario rules. The BoolQ-style passage generator audits supplied answer labels and text edits locally.

## Contents

- [**`PRINCIPLES.md`**](PRINCIPLES.md) — The Nine-Invariant Generator Contract: oracle-backed unique derivation, rejection-first extraction, held-out evaluation rails, surface-extraction & codebook-permutation gates, counterfactual perturbation discipline, progressive `K = 4` staging, and failure-to-gate promotion.
- [**`FIVE_FAMILIES_WORKED_EXAMPLES.md`**](FIVE_FAMILIES_WORKED_EXAMPLES.md) — Worked examples showing how the model sees each of the five public reasoning families (`RuleTaker -> ProofWriter -> CLUTRR -> BoolQ -> LogiQA`), why visible text steps alone stall without progressive withdrawal, and where staging requires sub-operation decomposition.

---

## Generator Modules (`../qsd_generators/`)

| Module | Benchmark / Operation Family | Answer computation or validation | Shortcut / Heuristic-Null Safeguards |
| :--- | :--- | :--- | :--- |
| [`qsd_generators.minibench`](../qsd_generators/minibench) | **MiniBench**: `ConvergeMini` (`C1`, `C2`, `C4`), `DivergeMini` (`D1`, `D2`, `D3`), `SocialBenchMini` | MiniBench verifier for ConvergeMini and DivergeMini, local scenario rules for SocialBenchMini | Nonsense/diverse vocabularies, `L1–L10` distractor & premise-order scaling (`chain_last`), verified `F1` strict-flip & `C1` distractor-hold `PairRecord/v1` pairs |
| [`qsd_generators.staged.horn_cwa_owa`](../qsd_generators/staged/horn_cwa_owa.py) | **RuleTaker & ProofWriter**: Positive/polarized Horn CWA & Stratified-NAF / OWA `Unknown` | `closure_with_provenance`, `closure_with_provenance_stratified`, `minimal_support_dag`, `apply_policy`, `derive_grid` | Balanced `(closure_support, polarity)` cells (`True`/`False` or `True`/`False`/`Unknown`); twin-chain symmetry-matched single-fact counterfactual swaps preserving fact count, rule count, fact-negation count, query polarity, `1`-per-fact predicate multiplicity, active chain-root degree on the queried entity, shared randomized fact/rule order, and complementary signed terminal conclusions in `open_ternary` |
| [`qsd_generators.staged.relational_kinship`](../qsd_generators/staged/relational_kinship.py) | **CLUTRR**: Multi-hop relational composition over 18 kinship classes | `RelationalSystem`, `project_relation`, `validate_relation_graph`, `check_partial_magma_associativity` | Strict-uniqueness gate (`is_strictly_unique()`, rejecting parallel-path ambiguity) + SHA-pinned fixed-point-free deranged codebooks (`e_NN != p_NN != a_NN`, eliminating the `42.1%` parallel-index shortcut) |
| [`qsd_generators.staged.conditional_argument`](../qsd_generators/staged/conditional_argument.py) | **LogiQA (Part B)**: Conditional chains, `Modus Tollens`, binary disjunctive case-splits, & specificity override | `classical_clause_consequence`, `specificity_override_query` | De-novo 4-way MCQs with 1 oracle-`True` conclusion and 3 named-fallacy non-derivable distractors, whole-word option-leak checks, and option-preserving premise-flip pairs |
| [`qsd_generators.staged.passage_counterfactual`](../qsd_generators/staged/passage_counterfactual.py) | **BoolQ (Part B)**: Passage-support counterfactual `yes` / `no` pairs | Local `audit_passage_counterfactual` checks opposite labels, the support-span edit, and token overlap | Bounded minimal-span edit ratio (`<= 0.35`), question–passage Jaccard neutrality (`abs(ΔJ) <= 0.08`), and answer-word (`yes`/`no`) absence gates |

---

## CLI Usage (`qsd-gen`)

The shared CLI imports the staged modules at startup, so all commands require [QSD v0.13.0](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0) on the Python path. With that release cloned alongside this repository, run `pip install -e ../Quantitative-Symbolic-Dynamics`.

```bash
# Generate MiniBench strict-flip PairRecord/v1 pairs
python3 -m qsd_generators.cli minibench --difficulty L3 --per-task 5 --output /tmp/minibench_l3_pairs.jsonl

# Generate QSD Horn CWA or OWA/Stratified-NAF staged curriculum + counterfactual pairs
python3 -m qsd_generators.cli horn --policy open_ternary --include-naf --count 12 \
  --curriculum-out /tmp/horn_owa_curriculum.jsonl --pairs-out /tmp/horn_owa_pairs.jsonl

# Generate QSD CLUTRR strict-uniqueness + deranged-codebook chains & edge-flip pairs
python3 -m qsd_generators.cli kinship --style coded --per-depth 6 \
  --curriculum-out /tmp/kinship_coded_curriculum.jsonl --pairs-out /tmp/kinship_coded_pairs.jsonl

# Generate QSD LogiQA Part B 4-way conditional MCQs & premise-flip pairs
python3 -m qsd_generators.cli conditional --count 12 \
  --curriculum-out /tmp/conditional_curriculum.jsonl --pairs-out /tmp/conditional_pairs.jsonl

# Generate & audit BoolQ Part B passage-support counterfactual pairs
python3 -m qsd_generators.cli boolq --output /tmp/boolq_counterfactual_pairs.jsonl
```
