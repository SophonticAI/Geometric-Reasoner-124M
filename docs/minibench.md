# MiniBench: A Controlled Benchmark for Convergent and Divergent Reasoning

MiniBench is a synthetic reasoning benchmark developed within the Sophontic
reasoning programme. It combines two complementary benchmark families:
**ConvergeMini**, which tests whether a model can integrate premises toward a
determinate conclusion, and **DivergeMini**, which tests whether a model can
compare, select, or exhaustively evaluate multiple reasoning paths.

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

The single authoritative public account of why MiniBench and the Perturbation
Paradigm exist is [Why this demo exists](provenance.md). This note describes
the benchmark itself; it does not create a second or shortened version of that
narrative.

## ProntoQA

ProntoQA is a controlled deductive-reasoning benchmark introduced by Saparov
and He. A typical problem describes fictional entities and fictional types:

> Alex is a tumpus. Every tumpus is a gorpus. Every gorpus is bright. True or
> false: Alex is bright.

The answer follows by chaining the premises. ProntoQA can vary the length of
that chain and can surround it with unrelated premises. Its synthetic words
help prevent models from answering through ordinary world knowledge.

These qualities made ProntoQA an excellent initial laboratory. The proof is
known, the expected answer is exact, and the depth of the reasoning can be
controlled. It was therefore one of the tasks used to study COCONUT and became
the first controlled substrate in the Sophontic latent-reasoning programme.

ProntoQA nevertheless tests a relatively narrow operation. Its central
structure is a convergent type-subsumption chain: one begins with an entity,
follows a sequence of `is-a` relationships, reaches a property, and returns a
True or False answer. Distractors make the prompt longer, but the model can
still succeed by finding and following the one relevant chain. The benchmark
does not normally require several live alternatives to be compared or a
multi-branch structure to be resolved.

## How ProntoQA works with COCONUT

COCONUT—Continuous Thought—is published work on training language models to
reason in continuous latent space. Its public curriculum begins with ordinary
textual chain-of-thought and progressively moves intermediate reasoning from
written tokens into latent computation. In simplified form:

1. **Textual stage:** problem → written reasoning steps → answer.
2. **Intermediate stages:** problem → some latent reasoning → remaining written
   steps → answer.
3. **Latent stage:** problem → predominantly continuous reasoning → answer.

ProntoQA is well suited to this curriculum because its proof steps are ordered
and explicit. Each stage can move a known part of the chain out of the written
trace while retaining an exact True/False target. It therefore provided a
controlled setting for comparing textual and latent reasoning behaviour.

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

Indeed, it could carry the opposite risk. The December 2025 paper *Do Latent
Tokens Think?* contended precisely this. The perceptive critics asked: If a
COCONUT-trained model is given a predictive shortcut, will it absorb and
follow that shortcut instead of the intended reasoning?

The result supports a precise conclusion. It does not prove that every
COCONUT result is a shortcut, that the original ProntoQA result was produced
by the same mechanism, or that latent reasoning is inherently unreal. It shows
that detokenization does not decide what the model is being rewarded to learn.
A richer latent space can absorb the wrong structure as effectively as the
right one when both predict the rewarded output. The complete relationship
among these findings is explained in [Why this demo exists](provenance.md).

## The result that led to MiniBench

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

Sophontic's MiniBench was built for that purpose. It expanded from the
ProntoQA-style control to six forms of reasoning: ordinary type chains,
property-mediated chains, transitive relations, question-dependent branch
selection, resolution of competing conclusions, and exhaustive multi-branch
search. The complete discovery sequence is documented in [Why this demo
exists](provenance.md).

Three limitations became especially important:

- **Operational depth:** ProntoQA primarily exercises one kind of chain
  composition.
- **Difficulty range:** the standard short-chain regime did not expose the
  model across a long enough ladder of proof depth, distractor load, and
  context length.
- **Causal control:** ordinary accuracy did not establish that the model's
  answer depended on the premises that made the answer correct.

Existing larger benchmarks were not an adequate immediate substitute. Tasks
such as large graph-reachability problems produced floor-level performance at
GPT-2 124M scale, making failure difficult to interpret: the task could exceed
the model's basic capacity regardless of its reasoning method. MiniBench was
therefore built as a new instrument—broad enough to test distinct operations,
but parameterised finely enough to remain experimentally interpretable at
small-model scale.

## ConvergeMini and DivergeMini

The conceptual distinction between convergent and divergent thinking has a
long history in cognitive science. MiniBench translates that distinction into
controlled symbolic reasoning.

**Convergent reasoning** integrates information along a determined path toward
one conclusion. **Divergent reasoning**, as operationalised here, keeps several
paths or alternatives available long enough to determine which one matters.
It may require query-guided selection, conflict resolution, or exhaustive
search. In DivergeMini, following any single chain must be insufficient for the
full reasoning operation.

The benchmark contains six task types:

| Task | Reasoning operation | Plain-language description |
| --- | --- | --- |
| **C1** | Is-a chain | The ProntoQA-style structural control: follow a type chain to a property. |
| **C2** | Property-mediated chain | A property activates or qualifies a transition within the chain. |
| **C4** | Transitive relation | Compose a relation such as bigger-than or older-than across several links. |
| **D1** | Query-dependent selection | Two branches are available; the question determines which branch is relevant. |
| **D2** | Competing-chain resolution | Two chains support opposing conclusions; an intersection rule resolves the conflict. |
| **D3** | Exhaustive branch search | Search three branches to establish whether a queried property is present or absent. |

The numbering preserves the benchmark's experimental development. An earlier
candidate, C3, expressed a property-mediated rule in explicit `if ... then ...`
language. Calibration showed that this was not a separate reasoning operation
from C2. Conditional and property-inheritance wording were therefore retained
as two surface forms within C2 rather than counted as separate tasks.

MiniBench was not assembled by merging ProntoQA with RuleTaker, ProsQA,
ProofWriter, CLUTRR, or another published benchmark. Its examples are
generator-native synthetic problems. Some operations naturally resemble
general Horn inference, graph search, or relational transitivity, but that
resemblance is not dataset provenance. Those external benchmarks entered the
broader Sophontic evaluation programme later as separate test surfaces.

MiniBench is best described as **ProntoQA-anchored, but not
ProntoQA-derived at the example level**. ProntoQA supplied the initial
laboratory, the structural control, and part of the controlled synthetic
regime. MiniBench supplied the broader operation space.

## How MiniBench is constructed

MiniBench uses a generative rather than a hand-authored design. Its generator
has three main layers:

1. **Logical construction.** The generator creates a graph of entities,
   types, properties, relations, and branches. It records the proof and the
   expected answer.
2. **Surface rendering.** The logical problem is rendered into language using
   multiple fictional-word families, sentence templates, premise orderings,
   entity declarations, and positive or negative questions. This makes it
   difficult to succeed by memorising one phrasing pattern.
3. **Symbolic verification.** A separate forward-chaining verifier derives the
   answer from the rendered premises. Invalid, unresolved, or ambiguous
   problems are rejected rather than admitted to the dataset.

Training and evaluation examples are generated as different instances with
different seeds. Answer classes are balanced, premise order can be shuffled,
and difficulty can be changed without changing the underlying task identity.
The same six operations therefore remain recognisable as the benchmark moves
from short and sparse problems to long and crowded ones.

## The difficulty ladder

The resulting surface was therefore both wider and more rigorous (due to the
perturbation paradigm) than the reasoning evaluations from which it had
departed. Nevertheless, following a sequence of further breakthroughs,
Sophontic's reasoners soon plateaued at perfect mastery of that surface. To
continue serving the program, the MiniBench was expanded from its initial
configuration (L1) up through increasing difficulty across its six operational
classes, ultimately reaching L10 and even beyond.

The public ladder specifies the same six operations through L10:

| Level | Nominal reasoning depth | Nominal distractor range |
| --- | ---: | ---: |
| L1 | 1–2 hops | 0–2 |
| L2 | 2–3 hops | 2–5 |
| L3 | 3–4 hops | 5–10 |
| L4 | 4–5 hops | 10–15 |
| L5 | 5 hops | 15 |
| L6 | 6–7 hops | 18–22 |
| L7 | 7–8 hops | 22–25 |
| L8 | 8–9 hops | 25–30 |
| L9 | 9–10 hops | 30–35 |
| L10 | 10–12 hops | 35–40 |

These values define the overall presets; effective premise counts vary with
the structure of a task family. For example, a transitive-relation problem and
a three-branch search problem use their distractor budgets differently. The
important point is that the ladder increases proof depth, competing structure,
irrelevant information, ordering difficulty, and context length in a
controlled way.

This produces a visual and scientific progression that ProntoQA alone cannot:
the same model can be followed from elementary reasoning through deep chains,
dense distraction, and multi-branch inference without changing to an
unrelated benchmark at each step.

That last point matters because the early COCONUT-method experiments showed a
pattern characteristic in machine learning: a 124m-parameter model could
master one family of reasoning and then lose those capabilities as the next
family was introduced. MiniBench made that destructive interference visible.
It also makes the alternative visible: reasoning operations that compose while
earlier capabilities remain intact.

## MiniBench under the Perturbation Paradigm

The advent of the Perturbation Paradigm changed the research question from
“Did the model give the right answer?” to “Did the model give the right answer
because it followed the facts that make the answer true?”

To achieve this one must change what counts as evidence. For each symbolically
verified puzzle in the current comparison, the evaluator makes one controlled
change:

- A **load-bearing perturbation** changes a premise that the proof depends on,
  and the correct answer must change.

The exact edit depends on the task. It may negate a terminal property, change
an entity assignment, switch the query-relevant branch, alter the rule that
resolves competing chains, or change a branch-terminal property. Every edit is
checked against the symbolic oracle.

This gives two complementary measurements:

1. **Original accuracy:** can the model answer the unmodified problem?
2. **Strict flip success:** is it correct before and after a load-bearing
   change, changing its answer when the proof changes?

Together, these distinguish an isolated correct answer from a correct answer
that follows the changed proof. The strict flip rate is the sole perturbation
metric in the current MiniBench demo.

An early MiniBench calibration also recorded an answer-preserving distractor
check under the auxiliary label `C1`. That diagnostic was reported separately
from `F1` flip rate. It is not included in the current 3,000-pair comparison,
does not contribute to strict flip rate, and should not be confused with the
MiniBench reasoning-family label that is also named `C1`.

## Provenance in summary

MiniBench has five principal lines of provenance:

- **Sophontic's cybernetic lineage:** a view of intelligence centered on the
  self-organization of complex systems and a natural suspicion of treating
  tokenized language as the substance of reasoning.
- **COCONUT:** evidence that a small language model might perform controlled
  reasoning without converting every intermediate step into words.
- **ProntoQA:** the initial controlled task and the surface on which ordinary
  accuracy and transferable reasoning demonstrably came apart.
- **Convergent/divergent reasoning:** the conceptual decomposition used to
  broaden the benchmark beyond single-chain inference.
- **The Perturbation Paradigm:** the paired causal test that establishes
  whether answers depend selectively on load-bearing premises.

It is an original Sophontic benchmark construction, not a collage of existing
benchmark datasets. ProntoQA is its springboard and control—not its full
content.

## Public role and continuing programme

MiniBench is the first public-facing benchmark of the Sophontic reasoning
programme. It provides a legible, controlled way to show models moving from
short deductive chains to deep, highly distracted, multi-path reasoning, while
also testing whether their answers respond to the facts that actually carry
the proof.

MiniBench does not mark the culmination of the Sophontic experimental
programme, nor the limit of the geometric reasoners' abilities. The in-house
and laboratory programme continues to expand beyond this public surface in
task breadth, developmental depth, and reasoning capability. MiniBench is the
first public window into that programme: a substantive benchmark in its own
right, and a deliberately bounded view of a larger body of ongoing work.

## Disclosure scope

This note describes the public benchmark, its ProntoQA provenance, its
relationship to the published COCONUT line of latent-reasoning research, and
its proof-changing counterfactual evaluation. It does not describe the architecture,
training procedure, internal measurements, or implementation of any Sophontic
reasoner. “Geometric reasoning” is used here as the public name of the research
programme, not as an architectural specification.

## References

- Michels, J.D. (2012). *The Sophontic Machine*. University of Oregon.
  DOI:10.13140/RG.2.2.33546.99520
- Guilford, J. P. (1967). *The Nature of Human Intelligence*.
- Hao et al. (2024). [Training Large Language Models to Reason in a Continuous
  Latent Space](https://arxiv.org/abs/2412.06769).
- Zhang et al. (2025). [Do Latent Tokens Think? A Causal and Adversarial
  Analysis of Chain-of-Continuous-Thought](https://arxiv.org/abs/2512.21711).
- Saparov and He (2023). [Language Models Are Greedy Reasoners: A Systematic
  Formal Analysis of Chain-of-Thought](https://arxiv.org/abs/2210.01240).
