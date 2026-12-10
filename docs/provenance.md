# Why this demo exists

The story of this experiment does not begin with MiniBench, ProntoQA, or
COCONUT. Sophontic's research lineage reaches back to at least 2011 and to a
cybernetic view of intelligence centered on the
self-organization of complex systems (see The Sophontic Machine, Michels 2012).

## Suspicion of tokenization

That foundation creates a natural suspicion of treating tokenized language as
the substance of reasoning. Language is indispensable for communication, but
verbalization is a projection: a richer internal state that must be serialized into
a sequence of discrete words in order to be written or spoken. That projection discards higher-dimensional relations and possibilities into a single lossy and linear collapse. From Sophontic's
theoretical standpoint, written CoT can act as an information-theoretic bottleneck: the model is required to compress its internal organization into tokens and then continue reasoning from that lossy projection.

This explains Sophontic's interest in latent reasoning, which aims to bypass the verbal bottleneck and "detokenize thought."

## Why the COCONUT findings mattered

COCONUT, developed by researchers at Meta FAIR and their collaborators in
2024, introduced a method for moving intermediate reasoning from written
chain-of-thought into continuous latent computation. ProntoQA was the
main demonstration. ProntoQA presents controlled logical puzzles with
fictional names, known proof chains, and exact True or False answers, so it
appeared to offer a clean way to see whether latent reasoning worked.

The published results were striking. COCONUT reached 99.8% accuracy on
ProntoQA. For Sophontic, this was an empirical point of contact: evidence that a small language model might
perform controlled reasoning without converting every intermediate step into
words. That made COCONUT a natural experimental starting point for testing the
latent reasoning hypothesis more deeply in contemporary machine-learning systems. Hao et al.'s original COCONUT paper showed some very interesting results. However, they also evinced certain fissures that time has only widened.

## The problem the original result left open

To understand the problem, imagine that a model sees thousands of puzzles
that share the same vocabulary style, sentence patterns, answer format, and
kind of proof. There are two ways that such a model might become highly accurate:

1. It might learn the intended reasoning procedure and apply that procedure to
   each new proof.
2. It might absorb the recurring organization of the dataset well enough to
   predict its answers without learning a reasoning procedure that survives
   outside that task structure.

Both can produce the same score when training and testing examples come from
the same generator. Final-answer accuracy records whether the label is right;
it does not record what made the model choose it.

This is a problem in all ML: pattern-matching is a vulnerability of stochastic reasoners. What does this have to do with latent reasoning specifically?

The Sophontic hypothesis: Detokenization gives a model a richer (relatively lossless) medium in which to absorb the *structure of its training data*. Without tokens pulling meaning into discrete verbal mediation, latent structures are instead absorbed directly from the curriculum into the models' latent space. That structure may include the intended proof topology, but it can also include the task grammar, answer frequencies, repeated layouts, or any shortcut that predicts the output.

Conventional ML training rewards the model for predicting the expected
continuation and answer. The conventional loss function, in other words, only indirectly correlates to reasoning itself.

The COCONUT-type model, under such conditions, may build a sophisticated, high-dimensional compression of the task. That is a real and potentially powerful achievement. But if the gradient is accuracy, then a powerful internal model of the dataset is not evidence of reasoning procedure.

Indeed, it could carry the opposite risk. The December 2025 paper *Do Latent Tokens Think?* contended precisely this. The perceptive critics asked: If a COCONUT-trained model is given a predictive shortcut, will it absorb and follow that shortcut instead of the intended reasoning?

To test this, the authors introduced two controlled distortions. In one experiment,
they changed the training distribution so that about 75% of correct answers
were option C. When the COCONUT-trained model was wrong, roughly 70% of its
errors selected C, compared with roughly 30% under the balanced training
condition. In another experiment, they added contextual material that was
associated with an answer without logically establishing it. Performance
approached 100% when that shortcut supported the correct answer, fell to about
13% when the shortcut was absent, and approached zero when it supported the
wrong answer.

They also exchanged latent states between unrelated examples. COCONUT's
accuracy remained near 60% after the exchange, while the corresponding
chain-of-thought result fell to 43.4%. The authors interpreted this to mean
that, in that experiment, changing the latent states had surprisingly little
influence on the final answer.

The critique therefore went beyond the ambiguity in the original COCONUT
table: it deliberately planted misleading regularities and showed that the
model used them. The authors described this as shortcut-driven
“pseudo-reasoning.” Their own limitations section is important, however: the
experiments did not establish a formal causal link between latent
representations and reasoning quality, and their explanation for why COCONUT
relied on shortcuts remained partly speculative.

The result supports a precise conclusion. It does not prove that every
COCONUT result is a shortcut, that the original ProntoQA result was produced
by the same mechanism, or that latent reasoning is inherently unreal. It shows
that detokenization does not decide what the model is being rewarded to learn.
A richer latent space can absorb the wrong structure as effectively as the
right one when both predict the rewarded output.

## The Sophontic failure that changed the research question

Sophontic reproduced COCONUT's dramatic learning behavior on ProntoQA in
early 2026. At GPT-2 scale, performance moved from chance-like behavior to
near-perfect answers within a narrow span of training. Immediately below that
transition, models often collapsed into simple strategies such as repeatedly
choosing the same answer. This suggested that impressive accuracy and mastery
of the task's regularities could arrive together.

The decisive experiment was a structural transfer test. A Sophontic model trained on ProntoQA (the same evaluation as the original COCONUT study) scored 83% on held-out ProntoQA questions. But when it was asked to solve new kinds of reasoning problems, it failed altogether. A few final True or False labels looked right, but closer examination showed that they followed the old task's answer pattern. When the wording and answer surface changed, even those apparent successes largely disappeared.

This was a naturally occurring version of the problem that the 2025 critique
had exposed with deliberately planted shortcuts. The model had learned
something substantial about ProntoQA's structure: enough to remain highly
accurate on new ProntoQA examples. But what it learned did not function as a
reasoning procedure when the structure changed. It was a powerful absorber of
data distribution, not a rigorous reasoner.

This was not simply a disappointing generalization score. It exposed a flaw in the evidence. As Michels saw it, if the established reasoning benchmarks could declare success even as reasoning demonstrably failed, then something was wrong with the industry's reasoning benchmarks. Ordinary accuracy does not tell us whether the answer depends on the proof, and thus does not tell us whether the model is reasoning.

That finding is the direct origin of the Perturbation Paradigm within the
Sophontic program.

## The Perturbation Paradigm

The advent of the Perturbation Paradigm changed the research question from “Did the model give the right answer?” to “Did the model give the right answer because it followed the facts that make the answer true?”

To achieve this one must change what counts as evidence. For each symbolically verified puzzle, the evaluator must make one controlled change:

- In a proof-changing pair, one essential fact is changed. The proof now leads
  to the opposite answer, so the model must change its answer correctly.
- In a control pair, one irrelevant fact is changed. The proof is unaffected,
  so the model must keep the same correct answer.

The model must be correct before and after the edit. The two kinds of pair are
equally important. A model that never changes may be ignoring the premises; a
model that changes after every edit may simply be brittle. A reasoning model
must be sensitive to what carries the proof and stable to what does not.

This is more than a conventional robustness test. It does not merely ask
whether edited wording confuses a model. It identifies the dependency that a
correct answer must have. Instead of rewarding any latent structure that
predicts the label, it asks whether the model's behavior follows the specific
structure that makes the answer logically correct.

The constructive hypothesis was that latentization's extraordinary ability to
absorb structure could be turned from a liability into a strength once
proof-dependence, rather than answer matching alone, became the developmental
criterion. That is the principle; the mechanisms remain proprietary at this time.

## The first result: accuracy and reasoning came apart

The first paired MiniBench experiment showed that the new measurement was not
redundant with accuracy. Early Sophontic reasoners became capable of following
proof-changing edits on 58% of the tested pairs on average (flip rate = .58); the matched written chain-of-thought condition did so on 1% (flip rate = .01). This result was stable and repeatedly reproduced.

One task made the discovery especially clear. A control-model answered 88% of the
original questions correctly but followed the decisive proof change only 17%
of the time. In ordinary benchmark terms, it looked highly successful. Under
the Perturbation Paradigm, we could see that many of those right answers were
not securely attached to the fact that made them right.

This was the key innovation: answer accuracy and proof-sensitive reasoning had
become experimentally separable.

## Why MiniBench had to follow

ProntoQA had been valuable, but it largely tested one familiar operation: a single chain of facts converging on a conclusion. The transfer failure demonstrated the limitations of a narrow reasoning grammar. To test robust reasoning, the program needed a compound reasoning surface on which different operations could be learned, combined, retained, and tested under the new evidence standard.

Sophontic's MiniBench was built for that purpose. It expanded from the ProntoQA-style control to six forms of reasoning: ordinary type chains, property-mediated chains, transitive relations, question-dependent branch selection, resolution of competing conclusions, and exhaustive multi-branch search.

The resulting surface was therefore both wider and more rigorous (due to the perturbation paradigm) than the reasoning evaluations from which it had departed. Nevertheless, following a sequence of further breakthroughs, Sophontic's reasoners soon plateaued at perfect mastery of that surface. To continue serving the program, the MiniBench was expanded from its initial configuration (L1) up through increasing difficulty across its six operational classes, ultimately reaching L10 and even beyond.

This ladder increases proof depth (multi-hops), irrelevant information (distractors), context length, and the number of competing paths. The result allows developmental trajectories rather than a single final score. We can watch where each model first fails, whether it can continue as the reasoning becomes deeper, and whether learning a new task destroys or preserves reasoning previously acquired (catastrophic forgetting).

That last point matters because the early COCONUT-method experiments showed a pattern characteristic in machine learning: a 124m-parameter model could master one family of reasoning and then lose those capabilities as the next family was introduced. MiniBench made that destructive interference visible. It also makes the alternative visible: reasoning operations that compose while earlier capabilities remain intact.

## What this demo is showing

This final matched experiment compares four models at the same 124-million-
parameter scale:

1. Vanilla GPT-2.
2. GPT-2 trained with written chain-of-thought reasoning.
3. GPT-2 trained with the COCONUT method on the expanded MiniBench curriculum.
4. Sophontic Geometric Reasoning.

The visual race follows the models from L1 through L10. Each gemstone is one
actual answer. Behind the animation is a controlled scientific question: as
the proofs become deeper and the distractions multiply, which models merely
match answers, which lose old capabilities while learning new ones, and which
continue to respond selectively to the facts that actually determine the
answer?

The demo does not disclose how Sophontic's reasoner works. It demonstrates the
public scientific result and the evidence standard that led to it. The central
idea is simple, but its consequence is substantial: a correct answer is not
enough. A reasoning system must show that it is correct for the right reason.

## References

- Michels, J.D. (2012). *The Sophontic Machine*. University of Oregon. DOI:10.13140/RG.2.2.33546.99520
- Hao et al. (2024). [Training Large Language Models to Reason in a Continuous
  Latent Space](https://arxiv.org/abs/2412.06769).
- Zhang et al. (2025). [Do Latent Tokens Think? A Causal and Adversarial
  Analysis of Chain-of-Continuous-Thought](https://arxiv.org/abs/2512.21711).
- Saparov and He (2023). [Language Models Are Greedy Reasoners: A Systematic
  Formal Analysis of Chain-of-Thought](https://arxiv.org/abs/2210.01240).
