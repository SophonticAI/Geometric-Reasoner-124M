# Perturbation Paradigm Methodology

The story of this experiment does not begin with MiniBench, ProntoQA, or
COCONUT. Sophontic's research lineage reaches back to at least 2011 and to a
cybernetic view of intelligence centered on the
self-organization of complex systems (see The Sophontic Machine, Michels 2012).

That foundation creates a natural suspicion of treating tokenized language as
the substance of reasoning. Language is indispensable for communication, but
verbalization is a projection: a richer internal state that must be serialized into
a sequence of discrete words in order to be written or spoken. That projection discards higher-dimensional relations and possibilities into a single lossy and linear collapse. From Sophontic's
theoretical standpoint, written CoT can act as an information-theoretic bottleneck: the model is required to compress its internal organization into tokens and then continue reasoning from that lossy projection.

This explains Sophontic's interest in latent reasoning, which aims to bypass the verbal bottleneck and "detokenize thought."

The single authoritative public account of this provenance is [Why this demo
exists](provenance.md). The methodology follows directly from that account.

This is a problem in all ML: pattern-matching is a vulnerability of stochastic
reasoners. What does this have to do with latent reasoning specifically?

The Sophontic hypothesis: Detokenization gives a model a richer (relatively
lossless) medium in which to absorb the *structure of its training data*.
Without tokens pulling meaning into discrete verbal mediation, latent
structures are instead absorbed directly from the curriculum into the models'
latent space. That structure may include the intended proof topology, but it
can also include the task grammar, answer frequencies, repeated layouts, or
any shortcut that predicts the output.

Conventional ML training rewards the model for predicting the expected
continuation and answer. The conventional loss function, in other words, only
indirectly correlates to reasoning itself.

The COCONUT-type model, under such conditions, may build a sophisticated,
high-dimensional compression of the task. That is a real and potentially
powerful achievement. But if the gradient is accuracy, then a powerful
internal model of the dataset is not evidence of reasoning procedure.

The decisive experiment was a structural transfer test. A Sophontic model
trained on ProntoQA (the same evaluation as the original COCONUT study) scored
83% on held-out ProntoQA questions. But when it was asked to solve new kinds
of reasoning problems, it failed altogether. A few final True or False labels
looked right, but closer examination showed that they followed the old task's
answer pattern. When the wording and answer surface changed, even those
apparent successes largely disappeared.

This was not simply a disappointing generalization score. It exposed a flaw
in the evidence. As Michels saw it, if the established reasoning benchmarks
could declare success even as reasoning demonstrably failed, then something
was wrong with the industry's reasoning benchmarks. Ordinary accuracy does
not tell us whether the answer depends on the proof, and thus does not tell us
whether the model is reasoning.

That finding is the direct origin of the Perturbation Paradigm within the
Sophontic program.

The advent of the Perturbation Paradigm changed the research question from
“Did the model give the right answer?” to “Did the model give the right answer
because it followed the facts that make the answer true?”

To achieve this one must change what counts as evidence. For each symbolically
verified puzzle, the evaluator must make one controlled change:

- In a proof-changing pair, one essential fact is changed. The proof now leads
  to the opposite answer, so the model must change its answer correctly.
- In a control pair, one irrelevant fact is changed. The proof is unaffected,
  so the model must keep the same correct answer.

The model must be correct before and after the edit. The two kinds of pair are
equally important. A model that never changes may be ignoring the premises; a
model that changes after every edit may simply be brittle. A reasoning model
must be sensitive to what carries the proof and stable to what does not.

Sophontic's MiniBench was built for that purpose. It expanded from the
ProntoQA-style control to six forms of reasoning: ordinary type chains,
property-mediated chains, transitive relations, question-dependent branch
selection, resolution of competing conclusions, and exhaustive multi-branch
search.

This ladder increases proof depth (multi-hops), irrelevant information
(distractors), context length, and the number of competing paths. The result
allows developmental trajectories rather than a single final score. We can
watch where each model first fails, whether it can continue as the reasoning
becomes deeper, and whether learning a new task destroys or preserves
reasoning previously acquired (catastrophic forgetting).

## Pair families

`flip` families edit a premise that is necessary for the answer. A strict flip
succeeds only when the model answers correctly before the change and after it.

`hold` families are supported for separate auxiliary studies that edit a
premise that should not affect the answer. They never count toward strict flip
rate and are not part of the current MiniBench demo curriculum.

The current MiniBench comparison uses only verified load-bearing flips so its
perturbation result has one unambiguous denominator.

## Negative Controls

Every release artifact should carry control reports:

- A seeded random closed-choice baseline.
- A vanilla GPT-2/MLX-LM closed-choice baseline.

Random controls should land near chance. Vanilla GPT-2 controls are not expected to solve the reasoning task; they help expose artifacts, cueing, and label priors.

For release-core artifacts, seeded random controls run over the full artifact. Vanilla GPT-2 controls use deterministic family-balanced sampling when bounded for runtime (`max_pairs=200`, `sample_strategy=family`, `sample_seed=17`). The manifest records the sample strategy, sample seed, source pair count, and report hash. Full GPT-2 controls are useful hardening, but the release-core standard is the documented family-balanced sample.

## Current Core Surfaces

ProsQA contributes DAG reachability and example-local concept-choice scoring. Its public pair families are:

- `topology_flip`
- `unreachable_subgraph_control`
- `reachable_deadend_control`

ProntoQA contributes True/False deductive chain evaluation. Its public pair families are:

- `terminal_property_flip`
- `distractor_property_control`

Both surfaces are canonical-source adapters. They do not substitute private synthetic tasks for recognized public benchmarks.

RuleTaker contributes closed-world True/False fact sensitivity. Its preferred public surface is generated directly from `tasksource/ruletaker` raw rows and has:

- `fact_flip`
- `fact_hold`

The older fact-flip converter is retained for provenance.
