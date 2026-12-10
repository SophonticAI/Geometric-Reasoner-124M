# Generator Principles

*A prescriptive contract for every generator and every claim-bearing eval
package in this programme. Names what every build must satisfy, not how to
build it.*

## Why this document exists

Phase A (RuleTaker via Horn engine), Phase D (OWA `Unknown` via closure
scaffold), and Phase E0 (canonical RuleTaker via the same Horn substrate)
each produced clean acquisition results on a 124M substrate. Phase E1 (CLUTRR
via natural-prose curriculum) did not: it accepted the public benchmark's
relation-word vocabulary as the answer space, the resulting curriculum let
surface extraction solve the trained depths, and the substrate learned an
extraction shortcut that competed with the prior Horn-CWA geometry for the
same K=4 latent block. The §14.1 falsifier triggered, but on a shallower load
than the cumulative-acquisition thesis assumed.

The successful phases had a structural property in common, and the failed
phase lacked it. The successful builds **controlled the training surface
end-to-end** — they generated curricula from a verified oracle, perturbations
from the same oracle, and gates that empirically ruled out the shortcuts that
would have made the eval signal hollow. The failed build inherited the public
benchmark's surface as the training surface and gated only the obvious leaks.
The pattern is the contract this document encodes.

## Theory anchors

This contract operationalises four programme papers:

- [Paper 2 (`2. CRYSTALLISATION_PAPER.md`)](../manuscripts/2.%20CRYSTALLISATION_PAPER.md) — the generator must make explicit what
  geometry it is trying to crystallise, and must not let a train-support patch
  or answer surface masquerade as the target operation.
- [Paper 3 (`3. DIMENSIONAL_REVELATION_PAPER.md`)](../manuscripts/3.%20DIMENSIONAL_REVELATION_PAPER.md) — the generator must expose the
  task's accessible dimensions, not merely emit a compact surface address.
- [Paper 7 (`7. FREE_ENERGY_IN_THE_MANIFOLD.md`)](../manuscripts/7.%20FREE_ENERGY_IN_THE_MANIFOLD.md) — staged curricula must give each
  gradient field enough exposure to contract inside the basin built by the
  previous stage.
- [Paper 8 (`8. MLP_READOUT_LIBERATION.md`)](../manuscripts/8.%20MLP_READOUT_LIBERATION.md) — the answer-position readout and gradient
  must have enough rank and the right form to shape the geometry the task
  actually requires.

The practical translation is simple: every generator spec names the
crystallisation target and the intrinsic operation object before it names the
answer label. A label, option letter, codeword, or relation token may be only
an address. A support patch can crystallise without the operator crystallising.
If the build trains the address while the operation lives in a row-local
relation, the surface can be oracle-clean and still geometrically wrong.

## The two rails

Every family in this programme has a **training service** and an **eval
service**. They are distinct rails. The training service is where we engineer
for compositional soundness, perturbation robustness, oracle-grade
verification, and staged latentisation. The eval service is the surface on
which transfer is demonstrated — the public benchmark plus any held-out
mechanism diagnostics we built and never trained on.

The training rail's job is not to increase row count. Its job is to supply the
control trajectory under which the intended operation geometry can crystallise.
The eval rail's job is not to reward a familiar surface. Its job is to ask
whether the crystallised operation travels to a held-out expression of the same
operator. If those two objects are not named, the split is administratively
clean but scientifically unformed.

"Who built it" is **orthogonal** to "which rail it belongs on." A synthetic
hard-pair eval we constructed ourselves belongs on the eval rail because it
enforces eval-rail discipline (held out from training, perturbation-controlled,
parser-gated). The public benchmark's standard accuracy belongs on the eval
rail too. The training service contains only artifacts we engineered against
the oracle and gated against leakage; it never contains a held-out eval row.
This is the discipline E1 violated without naming it.

## Nine invariants

Every generator and every claim-bearing eval package must document how these
invariants apply, or explicitly label exceptions as compatibility diagnostics.
Inherited public-benchmark surfaces (e.g. the raw HuggingFace eval splits) do
not satisfy oracle-backed generation in the same way our synthetic artifacts
do; they are admitted as compatibility diagnostics with that status named in
writing, not silently. Any build that fails to satisfy the relevant invariants
in writing fails closed at the launch gate. These are constraints on the
artifact, not on the framework.

Before invariant 1, every family manifest/spec must name:

- `crystallization_target`: the geometry intended to become stable;
- `trained_support_object`: the support patch the training rows directly
  expose;
- `operation_object`: the intrinsic computation being induced;
- `address_surface`: the emitted label/token/code/letter;
- `claim_expression`: the held-out surface on which the crystallised operation
  is tested.

If `trained_support_object` and `crystallization_target` are the same, the
claim is a trained-support claim, not an operator claim. If
`address_surface` and `operation_object` are the same only by assertion, the
build has not passed the Paper-3/Paper-2 contract.

### 1. Oracle-backed generation

Every training row carries a verifier-derived answer. The verifier is a
symbolic mechanism the generator commits to in writing — Horn engine,
kinship-graph closure, modus-ponens chain, whatever the family requires. Any
row whose verifier-derived answer disagrees with the dataset's putative gold
is **dropped**, never patched. Phase A's symbolic curriculum dropped 10.1% of
source rows on engine-vs-gold disagreement; that ratio is the discipline, not
a defect to be eliminated. A generator that cannot drop bad rows is not
oracle-backed.

**Unique answer, not merely valid answer.** The verifier contract is that
the answer is *uniquely* derived under the declared operation. "Gold is
among candidates" or "gold is consistent with the proposed derivation" are
insufficient for claim-bearing rows unless the family spec explicitly
defines a multi-answer task and scoring rule. Phase A's Horn engine had
single-derivation by construction (forward-chaining closure is unique);
CLUTRR's relation-composition admits multiple consistent answers when the
graph contains parallel paths, and a verifier that accepts the weaker
"valid-but-not-unique" condition silently ships ambiguous rows into both
training and eval. The CLUTRR-v2 red-team pass found 69 train + 32 standard
+ 71 hard-pair-original rows under this failure mode; that is the negative
example. The verifier must assert exactly-one-derivation, or the family
spec must declare and score the multi-answer task explicitly.

**Decorrelated coded vocabularies.** If a generator uses coded premise
symbols and coded answer symbols (`e_NN`, `a_NN`, `rel_X`, etc.), their
namespaces and orderings must not expose a deterministic map between
premise codes and answer codes. Parallel orderings — where `e_04` maps to
`a_04` by construction — are treated as surface leakage and gate-fail at
launch, unless the row is explicitly marked as a memorisation-sensitivity
ablation and excluded from the primary metric. The CLUTRR-v2 red-team pass
found a last-`e_NN` → `a_NN` heuristic hitting 27.9% overall and 42.1% at
depth 2 against an 18-way chance floor of 5.5%; that is the negative
example. Codebooks must be independently permuted at build time, with the
permutation pinned to the codebook artifact's sha so reproducibility is
preserved.

### 2. Rejection-first corpus extraction

When the generator extracts structure from a natural-language corpus
(BoolQ-style, LogiQA-style, future Wikipedia or domain-specific sources), the
extractor is a **high-precision filter that is allowed to reject most
proposals**. The product is not a clever extractor; it is the filtered set
that passed verification. Four artifact-level statistics are first-class
output of every corpus build: proposal yield, verification pass rate, balance
coverage, leakage rate. A corpus extractor that does not measure these is not
production-ready.

High pass rate is not automatically suspect; **high pass rate without
adversarial proposal diversity and measured rejection reasons is suspect**.
The discipline is that the extractor's proposal distribution exercises the
verifier — surface forms vary, near-miss cases are sampled, the rejection
reasons are categorised — and the resulting pass rate is what it is. A build
that reports 95% pass with no diversity audit is shipping unmeasured residue.

### 3. Held-out eval surfaces

Every eval surface — public benchmark *and* our own synthetic hard-pair
mechanism diagnostics — is disjoint from training by source-group key, graph
template key, paraphrase family, and any other axis the generator exposes.
Train/dev/eval splits are by *family*, not by item. Pair neighbours never
straddle the split. A v2-style CLUTRR hard-pair file that shares a graph
template with a training row, even under different rendering, contaminates the
eval rail and invalidates pair-flip as a mechanism signal.

### 4. Surface-extraction gates as first-class artifacts

Lexical leakage (gold label literally in prompt), morphological leakage (alias
or stem of gold label in prompt), heuristic leakage (any deterministic
shortcut over depth, gender, edge position, edge multiset, last-token, or
first-edge that achieves above-threshold accuracy on the eval surface), and
template leakage (paraphrase or surface family predicts the answer) are all
verified empirically before launch, not asserted by inspection. A build that
asserts "no surface shortcut exists" without running the heuristic baseline
suite is not gated.

The threshold every generator must meet: no deterministic heuristic exceeds
chance + a small margin on the primary eval slice. The specific margins are
declared per family; the discipline is universal.

### 5. Perturbation discipline

For every claim-bearing eval pair, the perturbation must satisfy: original
gold absent from original prompt, perturbed gold absent from perturbed
prompt, original gold absent from perturbed prompt, perturbed gold absent
from original prompt. The perturbation re-derives a unique new answer under
the same oracle that derived the original. The change is at a single
load-bearing position. Pair-flip metrics computed over rows that violate any
of these conditions are not mechanism evidence; they are surface-tracking
proxies. The Phase E1 audit (38/38 depth-2 originals with gold-in-prompt;
19/38 perturbeds with gold-in-prompt) is the negative example.

Primary perturbation pairs satisfying the four-way gold-absence condition are
**mandatory** for any claim-bearing pair-flip metric. The broader
invariance-control suite — neutral rewrite (answer-preserving), distractor
flip (answer-preserving), entity rename (answer-preserving), load-bearing
flip (answer-changing), query swap (answer-changing) — is **required before
making broad proof-sensitivity or invariance claims**. A first build that
ships only the primary hard pairs satisfies this invariant for narrow
acquisition claims, provided it explicitly defers the broader claims until
the control suite lands. The model is sensitive to the load-bearing/query-swap
arm and invariant under the neutral/distractor/rename arm; that difference
is what proof-sensitivity means operationally, and it cannot be claimed
without measuring both.

**Transformed-side trainability.** A transformation family used for a
claim-bearing perturbation eval must also be generatable as first-class
train/dev/claim rows on disjoint partitions. "Original" and "perturbed"
are construction provenance, not learning categories. If the transformed
side requires the same operation as the original side, the generator must be
able to emit the transformed side with the same oracle answer, verifier
status, structured trace, staging chain, and manifest coverage that make an
ordinary training row admissible. A transformed eval side that lacks the
oracle trace required by the training service is an eval-only diagnostic,
not evidence that the training service covered that transformed
distribution.

For staged latentisation this is fail-closed: transformed training rows must
carry oracle-emitted chain steps, because rows without chains are not
stageable. A generator may defer transformed-side trace synthesis only if
the manifest marks the surface as diagnostic-limited and the paper-side
claim restrictions name exactly what cannot be claimed. That deferral is a
blocker for any claim that the trained curriculum covered the transformed
distribution. Train/dev/claim transformed partitions must be frozen
independently from the held-out eval file; claim rows, claim-derived rows,
and claim-selected successes never enter training or anchors.

For operational symbolic families, this is an affirmative generator
obligation, not an archive-mining hope. If a finite inherited source pool
cannot supply enough template-disjoint transformed train/dev/claim rows after
the real gates — original+perturbed template firewall, prompt decontamination,
exact-duplicate collapse, heuristic audit, and per-slice power floors — the
correct repair is to generate additional verified source families or narrow
the named claim. It is not to relax the firewall, train on claim-derived
successes, or keep re-carving the archive until a convenient table appears.
Source-pool exhaustion is a diagnostic of missing generator coverage, not a
ceiling on the model or on the CLUTRR operation family.

Any generator-exposed surface-variation axis must be absorbed by the split
identity used for disjointness. If a generator can render the same proof with
different fact order, entity/path labelling, lexicalization, or other
surface-only variation, train/dev/claim must split on a proof/family key that
keeps those variants together, and the freezer must report a zero-straddle
gate for that key. A template-key firewall that changes with the surface
variant is not sufficient by itself.

The CLUTRR-v2 partial-mastery failure is the negative example. The v2 build
correctly held out the hard-pair eval and prevented direct leakage, but it
deferred perturbed-graph structured-chain synthesis. Because staged
latentisation consumes structured chains, edited graphs were excluded from
the training curriculum rather than merely missing a cosmetic field. Branch
A then found the model mastering original-side kinship much more strongly
than perturbed-side kinship; relation-sequence overlap between original and
perturbed sides collapsed with depth (roughly 0.44 Jaccard at depth 2 and
zero at depths 7+). The correction is generator-side: synthesize oracle
traces for edited graphs, publish edited graphs as first-class curriculum
rows on fresh disjoint partitions, audit original/transformed distribution
parity, and fail the freezer if any training-side transformed row lacks its
structured chain.

### 6. Staging discipline

Every training row that participates in staged latentisation carries a chain
of intermediate reasoning steps the oracle generated. The chain steps are
per-rule monotonically orderable; the staging schedule withholds them one at
a time from the textual training input into the K-slot latent block. The
chain is *what the staging schedule climbs*; it is not decoration. Curricula
that train on `(question, answer)` pairs alone, without an oracle-emitted
chain, are not stageable, and any acquisition obtained from them is not
evidence about staged latentisation.

The relationship between chain length, `steps_per_stage`, and
`max_latent_stage` is named at curriculum-build time, not deferred. K (the
latent slot count) is an architectural decision separate from staging depth
and is held fixed across phases unless explicitly varied as an ablation.

**Curriculum regime is mechanism design.** For staged latentisation, the
generator is not merely providing data. It is specifying the control system
that determines whether the same K-slot substrate becomes an instance
memoriser, an underexposed inert model, or an operation-generalising
reasoner. The build must name the intended universe x exposure regime:

- `capacity_smoke`: few instances, many epochs. This can prove that the
  substrate can execute the operation latently, but it does not establish
  held-out operation generalisation.
- `memorisation_breaker`: a larger universe that makes instance replay
  difficult. This is incomplete unless the stage clock is scaled with the
  new universe.
- `generalisation_builder`: a large-enough universe plus enough epochs per
  stage and enough full-withheld tail exposure for the operation itself to
  internalise.
- `readout_preserving_builder`: a staged curriculum that accounts for the
  coupled cost of withholding proof text: latent replacement must form
  while the visible proof-to-answer reader is no longer being reinforced.

The schedule clock is measured in frontier epochs, not inherited raw
steps. A claim-bearing staged launch manifest must pin `train_rows`,
effective frontier rows per optimizer step, estimated `steps_per_epoch`,
target epochs per stage, computed `steps_per_stage`, stage-open steps,
full-withheld tail epochs, and the depth/step distribution. Scaling the
corpus while copying a smaller run's `steps_per_stage` is a different
curriculum, not the same experiment at larger N.

Adding data is legitimate when a clean, shortcut-hostile curriculum shows
instance overfit. But "more rows" is not the intervention by itself; the
build must pair the expanded universe with an exposure-valid clock. A
generator/freeze artifact is not launch-ready for staged latentisation
until it is both oracle-clean and schedulable.

### 7. Parser-gated open generation

Open generation is the target response format. Constrained closed-choice
scoring is the **bridge** to open generation: it provides reproducible
mechanism reads for early acquisition work while the open-generation
parser is being developed and validated against the bench's expected
answer format. Per-family parsers are themselves tested artifacts —
agreement with the constrained scorer on a hand-labelled subset is the
validation gate. The constrained scorer remains the cross-phase
comparison metric until parser-vs-substrate agreement is verified to a
family-specific threshold (default target ≥99%, unless a family spec
justifies a different threshold against the bench's intrinsic
answer-format variance).

**Closed-choice readout policy (training and diagnostics).** Per
[Paper 8 (`8. MLP_READOUT_LIBERATION.md`)](../manuscripts/8.%20MLP_READOUT_LIBERATION.md) and the runbook's mechanism gate
(the launch-time mechanism gate), every claim-bearing answer surface
trains under a task-shaped MLP head whose output dimension matches the
task's closed-choice space: 2-way binary, 3-way OWA ternary, 18-way
CLUTRR-v2 kinship, etc. The legacy fallback of mean-logprob via
`lm_head` for non-binary tasks is the rank-1 circular-constraint regime
Paper 8 was written to escape; using it for training on a multiway task
silently restricts the answer-discriminative geometry to one dimension
and produces the failure mode documented in the 2026-05-26 CLUTRR-v2
rank-1 diagnostic run.

Do not conflate the **training-gradient readout** with the **claim
surface**. A task-shaped MLP head is mandatory for the answer-position
gradient in MLP-readout latentisation, and its argmax is a mandatory
mechanism diagnostic. For Paper-8-style latentisation, the MLP is the
training-time geometry-shaping scaffold; it is not the default deployed
claim readout. The family spec must separately declare the final claim
surface as the model's own readout: `lm_head`/open generation,
constrained `lm_head` mean-logprob, or a staged handoff from MLP-visible
geometry into one of those surfaces. MLP-head success proves hidden
geometry/readout availability and can trigger handoff diagnostics, but it
does not by itself complete an LM/open-generation mastery claim.

A run that deliberately deploys an MLP classifier as the final answer
surface is a separate architecture/readout variant, not a Paper-8
latentisation claim. It must be labelled as such in the launch manifest
and paper pre-registration and cannot be used as a substitute for
`lm_head`/open-generation mastery. New family launch kits must declare
their heads via the trainer's `--multiclass-heads` argument, verify head
coverage at launch-time (mechanism gate), and emit a readout matrix whose
metric names identify their surface (`mlp_*`, `lm_mean_*`, `open_gen_*`)
and whether each metric is claim-bearing or diagnostic.

**Row-local pointer and option-binding policy.** Multiway closed-choice tasks
split into two kinds. Some tasks have a global label vocabulary: `True` versus
`False`, OWA `Unknown`, CLUTRR kinship labels, or another fixed semantic class
whose meaning is stable across rows. A task-shaped fixed head can train that
surface because the same output coordinate means the same object everywhere.

Other tasks have row-local addresses: A/B/C/D option letters, shuffled option
indices, or any code whose target is determined by matching a derived object to
this row's candidate list. A fixed map `h -> {A,B,C,D}` is not the intrinsic
operation. Under answer-balanced, option-shuffled construction, the same
derived conclusion content must map to different letters across rows. The
letter is therefore the address surface of a Paper-3 operation object:

```text
operation object: derived conclusion
readout form: match(derived conclusion, row option)
address surface: option letter/index
```

For row-local pointer tasks, the generator/trainer must expose the match
interface as a first-class target or diagnostic. Valid implementations include
a relational option scorer, a conclusion-text/object reconstruction target
followed by option matching, or an explicitly declared open-generation surface
that generates the conclusion rather than only the option address. The old
letter head may remain as `letter_address_diag`, but it is not the mechanism
claim unless the spec proves the forward path includes the row options and the
readout can condition on them. LogiQA Step-5 is the reference negative example:
epoch-scaled staging built generalising partial-withhold geometry, but the
full-withhold A/B/C/D head sat at the entropy floor because the retained proof
suffix and its proof-to-choice pointer disappeared.

**The three readout tiers, and the bridge between them.** A task-shaped-MLP
family has three distinct answer-position readouts; do not collapse them.
`mlp_mechanism` (the MLP-head argmax) is a *diagnostic* proving the geometry is
acquired — never the deployed claim. `lm_bridge` is the model's own `lm_head`
readout *after* a frozen-backbone readout-alignment phase, proving the geometry
is `lm_head`-readable. `lm_claim` is the deployed `lm_head`/open-generation
surface — the actual claim. The indirect rotation from MLP geometry onto the
untied `lm_head` completes during the main run for binary tasks but only
*partially* for higher-cardinality, multi-token-label tasks; a brief phase that
freezes the backbone + MLP and trains *only* `lm_head` on the (masked) answer
token completes it without touching the substrate or the geometry. Therefore a
family whose `lm_claim` reads at chance has **not** refuted acquisition until
the `lm_bridge` tier is run — `lm_head` stagnation may be *incomplete handoff,
not absent geometry*. The phase recipe, tier definitions, and the CLUTRR-v3
reference instance (`lm_head` claim readout 0.43→0.70 ≈ MLP 0.71, training
`lm_head` only) are in [Paper 14](../manuscripts/14.%20Oracle-Driven%20Progressive%20Latent%20Internalisation.md).

The substrate has open-generation capability from COCONUT's design (Phase 4b
ran at 97% chain-parsed flip). What constrained scoring gave up by switching
was open-gen reporting; what it gained was cross-family comparability and
parser-bug isolation. The migration back to open generation is staged, not
flipped.

**Scoped catalyst pressure for fused address surfaces.** When a fused deployed
surface hides several coordinates, do not globally train the deployed readout to
imitate a catalyst. First factor the failures by operation coordinate and
readout tier. Then apply extra F-extension pressure only where the catalyst is
the better local teacher or where the missing coordinate has been isolated by
controls. If another factor's deployed channel already beats the catalyst,
global imitation will erase a grown reader.

The LogiQA Step-5 d2 distillation run is the reference instance. A global
`conclusion_match -> answer-token` KL moved the intended polarity-d2 cell
substantially (generated 0.119 -> 0.381; `letter_emission_wrong` 295 -> 154),
but it also pulled rule-following down toward the catalyst
(d1 0.938 -> 0.925, d2 0.944 -> 0.875, d3 0.619 -> 0.488). The generator/trainer
rule is therefore: make hidden coordinates load-bearing with scoped catalysts,
but scope to the operation relation, not a convenient row-level value. The
`meta.gold_negated` follow-up is the cautionary example: it selected negated rows
across all factors and one side of polarity pairs, not the polarity-tracking
relation itself, and the observed run backfired. The current-code `scope=all`
control reproduced the original global run exactly (`generated` 0.664,
`match` 0.788, `letter_emission_wrong` 154), so the trainer-code boundary is
exonerated; the row-value scope is the failed object. Use matched contrastive
rows or another audited coordinate tag that proves alignment with the operation
being repaired.

**Operation-forcing pressure is a building-rung instrument — scope it by rung,
not only by operation.** The rule above scopes catalyst/distillation pressure by
operation-vs-row-value. The second axis is the rung. Adversarial twins, distractor
contrast, and compare objectives also build geometry; they belong on the rung that
builds the targeted factor (the comparator / verdict / address rung), never on a
pure-expression rung. Placed on the expression rung they conscript the deployed
readout into *recomputing* the operation rather than expressing it, which turns
the readout operation-referential and erodes the geometry it should express. Train
expression on clean, non-operation-forcing data — ideally in the frozen-backbone
`lm_bridge` regime, the principled place to make a deployed readout express built
geometry; expression-training that cannot freeze the backbone must monitor geometry
retention as a first-class signal. The LogiQA Step-5 comparator-MLP run is the
cautionary instance beside d2 distillation: the match/address rung used the
MLP catalyst correctly (`lm_head` expressed it, agreement 0.9985), but
100% polarity twins on the **conclusion** generation rung trained the `lm_head` to
compare-then-emit instead of read out — conclusion expression fell to 93/320 (vs
278/320 under a clean, non-twin expression regime on identical rows) and `conclusion_match`
eroded 0.963→0.762.

**Universal discernment-surface derivation.** Every claim-bearing family build
must publish a derivation of the complete known discernment surface before
launch. This is the total map from the algebra to the bytes: every operation
factor, rung, supervised target unit, fixed-vocabulary coordinate, generated
span, parser/scorer surface, readout bridge, row-local address, and
diagnostic-to-claim handoff that touches the claim scope must be assigned to a
derived factor cell. A declared checklist is not enough; the artifact must say
what algebra/object generated the factors. The executable upstream artifact is
`symbolic_operation_space_report`: algebra in, complete derived cells and
contrast obligations out, with a missing-support map over the actual post-filter
bytes. Projection artifacts (`operation_rung_discernment_map`,
`generated_surface_operation_map`, readout-boundary maps, and surface-coverage
reports) consume this report; they do not define completeness.

Each entry must name the operation/factor, the mechanism site that builds it, the
expression surface that says it, every discriminating axis that can carry a
shortcut, the factor cells derived on those axes, the observed post-filter
counts, missing cells, minimum support per cell, the oracle contrasts that make
the cells load-bearing, and the transfer certificate `T_k(S_train -> S_claim)`
whenever the claim says the factor was learned or generalizes. A family may
narrow the claim, but it may not leave an answer-bearing surface or known
discriminating factor unmapped. Missing maps, undeclared factor axes, unassigned
surface units, missing cells, computation assigned to a pure expression surface,
or missing transfer for a learned-operation claim are launch blockers. CLUTRR A6
is the reference miss: answer labels, meta-compositions, and even the
claim-required surface realizations were not enough; the build also had to derive
and cover the anchor-relative branch-role cells that distinguish "ego's child"
from "ego's sibling's child."

**Every operation rung needs its own discernment set.** It is not enough for a
distinction to be present upstream, globally balanced, or learned well enough to
move the final label in easy cells. For every rung in the algebraic composition,
the generator/freezer must publish an `operation_rung_discernment_map`:

```text
rung_id
operation_ids
source_object -> target_object
required_distinctions
oracle_contrasts
support_report over post-filter training bytes
diagnostics / per-row ledger fields
discernment_factor_derivation
```

For each required distinction, at least one oracle contrast must make that
distinction load-bearing on that rung. If polarity matters at both
`facts/rules -> conclusion` and `conclusion -> option address`, it must be
forced at both sites. A polarity contrast that proves conclusion derivation does
not prove address selection. The LogiQA clean-surface result is the reference:
the model wrote the right conclusion on polarity-d2 (`282/320`) but still emitted
the wrong letter on `73/320` rows because the final
`answer content -> exact option match -> address` rung had not been fully
hardened. The validator is
`scripts/validate_operation_rung_discernment_map.py`, backed by
`operation_rung_discernment_map.schema.json`. Use `prelaunch_support` mode to
gate the oracle support before a build launches; use `posthoc_transfer` mode
when a diagnostic repair decision depends on train-support -> claim-support
transfer. Claim-bearing launch gates reject missing or failing maps. If the
entire result is diagnostic-only, declare that before training; otherwise absence
of the map is itself a blocker.

**Generated-response surfaces require an operation map.** For every response-tail
or open-generation build, enumerate the full text surface supervised by the
deployed `lm_head` before launch. Each emitted segment must be classified as
`result_expression`, `address_expression`, `format`, `articulation_target`, or
`computation`, with the mechanism/catalyst site named for any operation it
touches. `computation` in generated text is a fail-closed blocker unless the run
explicitly claims generated articulation as the object of study. Otherwise the
operation belongs in the latent geometry, built by a mechanism head/catalyst, and
the `lm_head` should express the result/address. The LogiQA protected-addrcmp
response would have failed this gate:

```text
Conclusion: <derived conclusion>      -> result_expression
A/B/C/D: match/mismatch               -> computation -> BLOCKER
Answer: <letter>                      -> address_expression
```

This gate is the mechanical form of the build-vs-readout rule. It prevents the
standard implementation drift where a response template quietly assigns the
deployed readout to perform the operation that the curriculum says should be
latent. The reusable validator is
`scripts/validate_generated_surface_operation_map.py`; the projection schema is
`generated_surface_operation_map.schema.json`; and the operation-site artifact is
defined against the registry in [`Quantitative-Symbolic-Dynamics` (`OPERATOR_ALGEBRA.md`)](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics).
Generated-response launch manifests pin a map by sha and the family hash gate
must reject missing or failing maps.

**Response-template order is mechanism design, not prose polish.** The response
surface is part of the F-extension; ordering changes the answer-position gradient
geometry. `"<conclusion>. Answer: <letter>."` forces the address through an
autoregressive conclusion-copy bottleneck, while `"Answer: <letter>. Conclusion:
<conclusion>."` puts the address ahead of that noise. Treat response order,
answer-token weighting, and response-tail gradient mass as first-class design
variables, not formatting. Reference: LogiQA Step-5 converged at conclusion-first
generated 0.645 vs answer-first 0.393 — the ~0.21 articulation gap was not an
ordering artifact, and conclusion-first is the canonical order.

**Deterministic readout-identifiability preflight.** A fused deployed label
surface is not launch-ready merely because the rows are globally balanced or
because the hidden geometry is linearly decodable. The generator must prove that
the readout receives the local distinctions it will need to express the
geometry. For every claim-bearing fixed vocabulary head or token surface, the
freezer publishes a `readout_boundary_map`:

```text
label -> rival_labels -> distinguishing factor(s) -> required contrast rows
```

The rivals are not guessed from a failed run. They are derived from the
operation algebra and oracle: labels sharing all but one factor, labels adjacent
under a quotient/normal-form relation, row-local address alternatives, or
frequency basins the surface can fall into when a computed factor is unread.
For CLUTRR this includes boundaries such as `son` versus `niece/nephew`,
`mother` versus `grandmother`, and gender pairs such as `brother/sister`.
For LogiQA it includes conclusion-preserved / option-address-swapped rows and
polarity-flipped rows where the matching option moves.

The freezer report must compute contrast support over the **exact bytes that
train the readout after all filters**, not over an unfiltered published
curriculum. Required fields:

- `boundary_id`, `label`, `rivals`, and the operation factor being isolated;
- train-row count and effective exposure for each boundary;
- oracle proof that the contrast changes only the named factor, or a written
  exception if the family cannot isolate it;
- rival-local decodability obligation: `D_k` must be measured against the
  boundary's `rivals`, not against a convenient easier label set;
- transfer obligation: the same rival-local direction must be fit on
  training-support rows and evaluated unchanged on held-out/claim rows
  (`T_k(S_train -> S_claim)`) with shuffled-fit controls;
- deployed margin obligation for the same rival set, when a deployed readout
  already exists (for example `logit(gold)-max(logit(rivals))`);
- claim-boundary safety: no claim feature-key overlap, proof-group leak, prompt
  answer leak, or claim-derived row;
- `missing_readout_boundary_contrasts`, blocking for readout-repair arms unless
  the arm explicitly declares that boundary out of scope.

This is the generator-to-oracle obligation Julian has been pointing at:
readout failures should not require a pod run to discover that the training
surface never forced the relevant distinction. The oracle already knows the
factorization and the rival labels; the freezer must turn that knowledge into a
preflight report and blocker. Global label balance, per-label row counts,
aggregate linear decodability, and boundary counts without rival-local transfer
do not substitute for learning the operation.

**The boundary map forces distinctions; it does not specify readout geometry.**
The `readout_boundary_map` is a diagnostic of *which* distinctions the training
gradient must make unavoidable — it is not a license to repair expression by
hand-drawing a directed margin on a frozen deployed head over the
observed-confusion rows. A margin arm may be a controlled diagnostic, but it is
not a substitute for the rival-local localizer. The CLUTRR `son` case is the
reference caution: `son` was certified at 1.0 on the collapse-bucket contrast,
and later at 1.0 inside the held-out `son` vs `niece/nephew` contrast, but the
train-fit `son` vs nibling direction scored held-out collapse-`son` at 0.000 and
the reverse also scored 0.000. That is memorization, not a learned operation.
The correct gate is:

```text
D(claim slice; gold vs top_wrong_rivals)
T(train support -> claim slice; gold vs top_wrong_rivals)
deployed margin for the same rival set
```

Only after that can the build choose stationary expression, richer deployed
expression, support repair, or geometry-building. The repair is field-shaping,
not specification: the generator supplies transfer-forcing distinctions across
structural regions, and the measured localizer chooses the regime. The oracle
forces the distinctions; the model finds the organization.

### 7.5 Eval runtime: distinguish statistical cost from implementation cost

Per-checkpoint eval wall clock is a programme-wide cost amplifier that
ripples through pod hours, drain throughput, and the cadence at which
operator intervention is possible. Two principles govern it, in order:

**Principle: vectorise before reducing N.** Before any monitor-tier
N reduction is proposed for a family, the eval implementation must be
audited for avoidable batching/vectorisation waste. A per-row K-way
scorer that runs K separate forwards per row is implementation cost,
not statistical cost — vectorise the K candidates into one batched
forward first; then consider whether the resulting wall clock still
warrants reducing N. The batched scorer must be **numerically
equivalent to the registered scorer** within floating-point tolerance
(per-row scores match) — it is a vectorisation of the registered
scorer, not a replacement. No switching readout surfaces, score
semantics, or candidate-construction logic just because it's faster.

**Principle: co-schedule before adding hardware.** After vectorising,
if a sweep is still slow, measure GPU utilisation under steady-state
single-process operation before assuming the wall clock is
irreducible. Per-row probes at µB=1 often leave a 4090 at ~30–40%
util because host-side overhead (Python, tokenisation, single-row
tensor construction) dominates each forward; memory footprint is
small relative to VRAM, so concurrent processes that write to disjoint
output dirs typically saturate compute at ~99% with two streams.
Process-level concurrency is a zero-code-change speedup that comes
before either reducing N or provisioning a second GPU. The runbook
records the rule and the canonical orchestrator pattern
(process-level parallelism).

**Principle: monitor fidelity vs claim fidelity.** Per-checkpoint
monitor evals may use a pre-published, sha-pinned stratified subset
of the full eval surface ONLY when it satisfies BOTH:

- *Coverage*: stratified by (label × depth) (or the family's
  equivalent), with non-empty cells and a default floor of ≥5 rows
  per cell unless a family spec specifies tighter. Coverage alone
  does not establish fidelity.
- *Power per slice*: the SE on every watched metric, slice, and
  comparison statistic (per-depth, per-label, per-arm, A-vs-C gap,
  etc.) ≤ the metric's alert tolerance / 2, so a real drop equal to
  the alert tolerance is detectable at ≥2σ outside noise on that
  slice. Aggregate-level SE does not substitute for per-slice SE;
  spreading N across slices dilutes per-slice precision.

Claim-tier evals use the full frozen surface (or a separately
justified claim subset) and are run on **every checkpoint used in
final paper claims, figures, stop-rule decisions, or post-hoc
interpretation** — paper-cited is a floor, not the whole set. If a
checkpoint's monitor read triggered an operational decision, that
checkpoint's claim-tier eval is required for the decision's permanent
record.

Monitor-tier results are not paper-claim-bearing, but they are still
operationally consequential: monitor corruption that drove an early
stop or alert requires the same SOP-A/SOP-B quarantine + re-run
discipline as claim-tier corruption, applied to the affected
operational record. Monitor-tier ≠ disposable.

Each family freezer publishes both tiers, sha-pinned, with names that
make the tier obvious (e.g. `..._hard_pairs_test_v2.jsonl` for claim,
`..._hard_pairs_monitor_v2.jsonl` for monitor). The launch manifest
declares which tier the in-loop watcher reads; the mechanism gate
(the launch-time mechanism gate) asserts the wiring.

**Doctrinal one-liner**: *Runtime pressure may justify a monitor tier
only after (1) the registered evaluator has been audited for avoidable
batching/vectorisation waste, and (2) the workload has been measured
under co-scheduled processes to confirm it is not host-overhead-bound.
Monitor tiers must be pre-published, sha-pinned, stratified, and
powered for every watched slice. Claim-tier evals remain required
for every checkpoint used in final claims or decisions.*

Worked example: CLUTRR-v2 mh A drain 2026-05-27 took ~5h per checkpoint
sequential, ~1.5h amortised at N=3 drain. Empirical breakdown showed
~99% of cost in the 4,500-row 18-way pair eval, scored as 162,000
separate teacher-forced forwards per checkpoint. Audit identified
~3–5× speedup available from batched (vectorised) candidate scoring
(implementation waste); the residual monitor-tier N for CLUTRR-v2 is
~1,600–1,800 rows for 3σ per-depth detection of the §14.1 A-vs-C 0.15
gap, with full 4,500 reserved for claim-tier 0.10-gap and stop-rule
precision. See the evaluation runtime analysis
for the empirical record + per-family doctrine derivation.

### 8. Build instances precede frameworks

Every operation-family build is an instance of these principles, not an
instance of a framework. CLUTRR-v2 is built with components named to
generalise (`codebook`, `renderer`, `oracle`, `curriculum_builder`,
`pair_builder`, `launch_gate`) but without a shared framework abstraction. The
framework crystalises through the *second* operation-family build (planned:
BoolQ via corpus extraction), at which point the shared abstractions are
defined against two concrete instances rather than against speculation. A
premature framework refactor bakes in the assumptions of the first build and
forces a rewrite at the second.

The corollary: `Public Bench/generators/` does not exist yet. It is created
when BoolQ forces the second implementation, not before.

### 9. Progressive widening discipline

Every new generator starts with the smallest claim-bearing slice that can
test the intended operation under the generator's oracle. A slice is the
minimal artifact set that makes a real claim possible: usually one response
surface, bounded depths or labels, a held-out eval surface, and the launch
gate/probes needed to make the claim meaningful. The slice is red-teamed
against these principles before any widening.

Widening is sequential, not opportunistic. A build expands only after the
prior slice has passed the relevant static artifact probes, oracle replay,
split/overlap checks, heuristic baselines, perturbation validation, and any
cheap tiny-model or small-run probes that could falsify the mechanism.
Expansion across labels, depths, response surfaces, response formats, corpus
domains, parser/open-generation reporting, or public-transfer diagnostics
creates a new artifact version, a new gate run, and a new red-team pass.

Failed slices are repaired or abandoned; they are not widened in the hope
that aggregate scale will wash out a defect. Pod experiments are the last
step after repeated local red-team passes, not the first real validation
step. This is the operational lesson of CLUTRR-v2: generate a slice, attack
it, refine it, then widen.

Generator-backed widening is allowed to create more verified examples. The
"do not manufacture power" rule means do not lower thresholds, leak claim
rows, count duplicates as independent evidence, or select successes after
seeing model behavior. It does **not** mean a symbolic generator must ration
itself to an inherited archive when the oracle can produce fresh,
template-disjoint families. A powered claim slice should be produced by
generation plus gates, then frozen before training.

**Warm-start / continuation-checkpoint selection invariant.** A continuation or
warm-start checkpoint must be selected on a *pre-declared non-claim tier* (a dev
or monitor surface), never on a claim-bearing one — picking the checkpoint on the
surface you will then claim is a form of selecting successes after seeing model
behavior. If a claim-bearing surface was used to pick it, the build must either
label that checkpoint selection-biased, re-verify the same choice on a dev tier,
or rerun from a dev-selected checkpoint. Reference: LogiQA step_35200 was
blind-`cm`-selected. The operator-side corollary is in the operator launch protocol
§4.1: the launch record states *how* the warm-start checkpoint was selected (dev
metric + value), not only its sha.

Surface variants are not independent proof evidence unless the split/freeze
explicitly treats their shared proof group as one family. Fact-order variation,
for example, is allowed as a renderer robustness axis only when train and claim
do not straddle the same proof group.

The concrete per-pass procedure that operationalises this invariant — read
the prior build's gate inventory from code, build the smallest closed unit by
reuse, run three test tiers, arrange an adversarial red-team with independent
verification, repair and mutation-prove, canonize, then re-freeze with teeth
— is specified in the build-and-red-team protocol. That runbook is to this
invariant what the operator launch protocol is to launch and
the diagnostic transfer protocol is to a surprising run: the `how` for the build
phase. A dispatch that hands over a build in progress should point at it; an
agent continuing a build should read it first.

## Capability Translation Discipline

The purpose of these gates is not to make the programme timid. It is to make a
strong capability claim durable. A model that masters the claim-bearing
surfaces in this battery has not merely learned to answer benchmark prompts; it
has learned to maintain and update dependency structure inside bounded textual
worlds.

The positive cross-family claim is:

> The model demonstrates held-out, perturbation-robust dependency reasoning
> over bounded textual task worlds: it can identify which premise, rule,
> relation, passage span, or argument constraint controls an answer, answer
> from that structure, and update the answer when the load-bearing unit
> changes.

This is a capability statement, not just an eval statement. It says the model
can perform local counterfactual analysis: when the supplied world changes in a
load-bearing way, the model changes the conclusion for the right reason. In
real-world-facing language, that supports systems aimed at policy/contract
clause analysis, code-path and requirement-change impact analysis, argument
auditing, case-rule reasoning, experimental-assumption checks, and other work
where the input is an explicit text world with a checkable consequence
relation.

The broader programme direction follows from that capability. New generators
should widen from toy worlds toward progressively less curated text worlds
while preserving the same dependency-test shape:

- structured symbolic worlds → public structured transfer;
- public structured transfer → natural prose counterfactuals;
- natural prose counterfactuals → heterogeneous argument and constraint tasks;
- bounded text-world reasoning → tool-assisted real documents, codebases,
  policies, scientific claims, and operational plans with verifiable outcomes.

Each widening step should ask the same practical question: can the model find
what conclusion depends on, preserve conclusions under irrelevant changes, and
update conclusions under relevant changes? That is the real-world capability
gradient this benchmark programme is meant to measure.

Claim discipline remains necessary, but it should sharpen the positive claim
rather than shrink it. The paper-side unit is:

```text
capability claim = practical capability translation
                 + eval layer + operation family + response surface
                 + train/eval rail status + control suite actually run
                 + named scope boundary
```

If only load-bearing hard pairs were run, the positive claim is
counterfactual sensitivity. If neutral rewrite, distractor flip, entity
rename, query swap, parser probes, and relevant ablation controls were also
run, the claim widens to proof-sensitivity plus specified invariances. Open-
ended truthfulness, real-world grounding, long-horizon autonomous reliability,
or domain expertise outside the supplied text require separate evidence; that
boundary keeps the core claim credible rather than small.

---

## Red-Team Review Checklist

The principles above tell a red-teamer what matters. The checklist below
tells them how to attack a build that purports to satisfy them. Every
adversarial question below maps to one or more invariants; a build that
cannot answer "no" (or "yes, by design") to every question is not
launch-ready.

### Adversarial questions

- **Solve-without-operation:** Can I solve the eval surface without performing
  the intended operation? Train a 1-layer logistic probe over prompt n-grams;
  if it beats the declared margin over chance, the surface is shortcut-prone.
- **Lexical leakage:** Does any visible prompt contain the gold answer, an
  alias, a morpheme of the gold, an answer-code clue, or an answer-label
  fragment? Scan with the family's leak banlist plus a held-out morpheme
  closure.
- **Split contamination:** Do train and eval share source groups, graph
  templates, paraphrase families, proof skeletons, pair neighbours, or any
  axis the generator exposes? Hash-collide every declared key across splits.
- **Oracle faithfulness:** Are the oracle traces actually faithful step by
  step? Re-derive a sample under the verifier; assert chain-step closure
  matches the gold answer; flag any row patched manually after oracle
  validation.
- **Perturbation validity:** Are perturbations load-bearing, unique-answer,
  and side-clean? Each pair must satisfy: original gold absent from original
  prompt, perturbed gold absent from perturbed prompt, original gold absent
  from perturbed prompt, perturbed gold absent from original prompt;
  perturbation re-derives a unique answer; original and perturbed answers
  differ.
- **Heuristic margins:** Do any of the declared heuristic baselines (majority
  label, depth/gender/transition prior, first-edge/last-edge policy,
  changed-edge-position policy, edge-multiset policy, ordered-`f_comb`
  policy, bag-of-codes logistic, prompt n-gram logistic, graph-shape-only
  classifier) beat chance by more than the family's declared margin? If yes,
  the artifact ships with the shortcut, not without it.
- **Aggregate hiding:** Are sparse labels, sparse depths, or sparse transition
  cells hidden inside aggregate metrics? Verify per-label, per-depth,
  per-transition, and (for multiway families) in-law/multi-token slices are
  reported alongside the headline. Phase E1's `clutrr_pair = 0.023` masking
  `pair_2 = 0.316` is the negative example.
- **Parser drift:** Does the open-generation parser lose or rewrite valid
  answers? Score a hand-labelled subset under both the parser and the
  constrained scorer; agreement below the family's declared threshold
  invalidates parser-gated reporting.
- **Silent rail crossing:** Is any public benchmark surface — original
  curriculum text, official eval row, official train row — being used as
  training material without that use being named in writing? Hash-collide
  the training set against every public artifact the family touches.
- **Self-inflicted block:** Is any *infeasibility / under-yield / collapse
  / "blocked"* conclusion reproduced by an INDEPENDENT second computation
  on the raw data — not read off the pipeline that produced it? A negative
  result that defeats the deliverable or kills a claim is a suspected bug
  in the build until its mechanism is traced to a specific line and
  re-derived a different way. It is doubly dangerous when it MATCHES a
  prior expectation (it gets rubber-stamped instead of scrutinised) and
  when a yield-reducing step (decontamination, dedup, hygiene, selection
  cap) reports only a count — require a worked example of *what* was
  dropped and *why*, and treat any large drop (>~50% of a partition) as a
  loud signal demanding the independent check. The negative example is
  CLUTRR-v3: a decontamination that deduped on *either* prompt silently
  collapsed the claim partition to ~12% of its true size; the wrong number
  was reported as "claim infeasible" and rationalised as "honest" because
  it matched a "do not manufacture power" prior. The mechanism (distinct
  perturbations of a shared original treated as duplicates) was obvious the
  instant the leakage-clean count was computed a second, independent way.
- **Deferred-control honesty:** Are deferred invariance controls (neutral
  rewrite, distractor flip, entity rename, query swap) clearly labelled as
  deferred in the build's claim language, rather than quietly absent?
  Deferring is permitted; pretending the controls were run is not.
- **Version-succession / family-crossing gate drop:** For a build that continues
  or succeeds a prior validated build (same-family vN→vN+1 *or* a B.1→B.2 family
  crossing — the crossing more so), was its gate inventory enumerated from the prior
  build's *validator/launch-gate source* (and the §A.4 record), or re-derived
  from the new spec's "deliverables" list? Diff the gates the prior validator
  runs against the gates the new build recomputes; any gate present in the
  former and replaced by a presence-only check (or absent) in the latter is a
  silently-dropped gate (§A.3 / §A.5). The negative example is CLUTRR-v3,
  which dropped the entire engine-verification layer this way. See
  the build-and-red-team protocol.
- **Capability translation:** Does the result text state the positive practical
  capability implied by the run, not just benchmark numbers and caveats? The
  translation must name the bounded text-world task shape, the dependency
  update capability, the measured eval layer / operation family / response
  surface / rail status / controls, and any scope boundary needed to keep the
  claim credible.

### Required red-team outputs

A red-team review of any build produces a written report with the following
fields. Reports that omit any field are not actionable:

- **Findings** with explicit severity (`blocker`, `claim-restrictor`,
  `caveat`).
- **Exact artifact paths and row IDs** for every finding — the file, the
  line number or row index, the field that failed.
- **Reproduction script or query** — what a second reviewer must run to
  observe the same finding.
- **Affected invariant** — which of the nine principles the finding
  violates, or which adversarial question above surfaced it.
- **Disposition** — whether the finding blocks launch (`blocker`), blocks
  claim-bearing interpretation while allowing the build to proceed
  (`claim-restrictor`), or is a reporting caveat that should appear in the
  paper but does not constrain the build (`caveat`).

A red-team review whose disposition is "all caveats, no blockers" does not
gate launch on its own; a review with one or more blockers does. The build
owner addresses blockers and re-submits; the red-team reviewer signs off on
the disposition before the launch gate runs.

### Suggested probes (examples, not the boundary)

The categories below are starting points for the kind of probes that have
caught real failure modes in this programme. They are deliberately
non-exhaustive — the point is to seed your thinking, not to cap it. If you
construct a solver, parser exploit, leakage test, or perturbation attack
that the eight invariants and the questions above do not anticipate, run it
or propose it. **A surprising failure mode is more valuable than another
green checklist.** Red-teamers are explicitly authorised to be experimental
and a little mischievous in service of truth; the failed probes that did not
fire are the ones the build needed to survive.

**Static artifact probes.** Lexical-leak scans on every prompt surface
(answer label, alias, morpheme, code clue, label-bearing entity name);
duplicate and near-duplicate detection within and across splits;
hash-collision audits on every declared key (source group, graph template,
paraphrase family, proof skeleton, pair neighbour, render template); answer
distribution by label, depth, transition cell; sparsity audits surfacing any
bucket with `n < declared_minimum`; metadata-field-leaks-into-prompt fixture
tests.

**Heuristic solver probes.** Majority label, depth-only, first-edge,
last-edge, changed-edge-position, sex/gender signature, edge multiset,
ordered f-comb, template family, answer-token-length bias, paraphrase-family
prior, source-corpus cue, last-clause policy, query-direction policy. Each
should be run as a deterministic classifier; any that beats chance + the
declared margin is a finding, not a curiosity.

**Oracle faithfulness probes.** Recompute every claim-bearing row's gold
answer from the source structure under the family's named verifier; assert
chain-step closure matches at every step; verify perturbations change exactly
one load-bearing unit; run unique-answer checks on perturbed and query-swap
rows; spot-check rows where the engine and dataset gold disagree (those
should have been dropped at generation, not patched).

**Ablation evals.** No-context answer prior (model sees no premise);
facts-shuffled prompt; entity-names-renamed prompt; sex-fields-removed or
randomised prompt; edge-order-reversed prompt; query-only prompt with
premise blanked. These isolate which prompt component the model is leaning
on; a high score on any of them is a shortcut diagnostic, not a competence
diagnostic.

**Tiny-model / small-run probes.** Train a shallow logistic classifier or a
small LM on the training surface alone, evaluate on the hard-pair eval; if
shortcuts beat chance + margin, the training surface ships them. Run a
short no-latent / control arm (matched-reset, build_stage=0) against the
held-out eval; if the no-staging arm matches the staged arm on the
acquisition metric, the curriculum is doing the work, not the staging. Both
of these are cheap to run before a full pod launch and rule out two
categories of false acquisition signal. The no-latent control is a probe
to rule out a *specific* alternative (the curriculum, not the staging, did
the work), established once per family/training regime — not a ritual to
re-run on every curriculum or data variation once that alternative is
ruled out; run a fresh control only when changing the substrate architecture
or staged withdrawal regime.

**Parser probes.** Adversarial valid answers (the bench accepts multiple
phrasings; does the parser handle them?); whitespace and casing variants;
synonymous outputs; partial answers; multi-token labels with mid-token
boundaries; refusal tails, hedging tails, repeated answers; outputs that
echo prompt fragments. The parser is correct iff it maps every
substrate-emitted answer the bench considers valid to the gold label.

**Stress probes.** Rare labels (the bench's tail-end answer classes); sparse
depths (where `n` is below the minimum-per-bucket threshold); in-law /
multi-token labels in CLUTRR; longest chains (depth-extrapolation edges);
edge-position extremes (first-edge-only perturbations, last-edge-only
perturbations); paraphrase families with lowest training support. These are
where benchmark-shaped acquisition fails first, and they're the most
informative probes per unit reviewer time.

**Anything else.** If you see a route to break the mechanism interpretation
that this checklist did not anticipate, the right move is to write it up as
a finding and propose the probe — even if your hunch turns out to be wrong.
The unfired probe that would have caught Phase E1's relation-word leak was
"does the gold answer literally appear in the original-side premise on a
sample of 38 rows" — a 30-second pandas-one-liner that nobody ran because
it wasn't on the checklist. Make that mistake impossible by treating the
checklist as a floor, not a ceiling.

A proposed-but-unfired probe should land in the review report with four
fields so the build owner can decide whether to run it: **target artifact**
(which file or surface the probe attacks), **estimated cost** (reviewer-time
or compute), **expected failure mode** (what the probe would surface if the
attack works), and **what result would change launch or claim status** (does
a positive finding block launch, restrict the claim language, or just
warrant a paper-side caveat). Probes filed without those four fields are
interesting; probes filed with them are actionable.

---

## What this document does not specify

This is a principles doc, not a framework spec. It does not specify:

- The codebook design for any particular family (CLUTRR-v2's
  `clutrr_v2_codebook_v1.json` is named in that family's spec).
- The renderer contract for any particular family (CLUTRR-v2's
  `primitive_blind_v1` is named in that family's spec).
- The exact heuristic-baseline suite for any particular family (each family
  declares which shortcuts are plausible and tests them).
- The shared abstractions across families (those are deferred to the
  post-BoolQ framework refactor).
- The training recipe (`steps_per_stage`, `max_latent_stage`, `K`,
  `anchor_frac`, etc.) — those are family-spec decisions.

What it does specify is the **invariants every family must satisfy**.
Compliance is checked at the launch-gate stage of every family's build. A
family-spec that does not name how it satisfies invariants 1–9 is not ready
for launch.

## Appendix A: Failure-to-Gate Promotion

The invariants above are the cumulative product of failures that already
happened. The discipline below is what keeps the next failure from being
absorbed as tribal memory: every red-team finding that reveals a
structural failure mode gets classified, and the classification determines
which artifact carries the durable gate.

This appendix is the protocol. It does not introduce new invariants; it
specifies what happens when an existing invariant or a future one is
exposed by a finding.

### A.1 Classification

Every red-team finding that reveals a structural failure mode — not a
typo, not a one-off implementation bug, but a class of error that another
build could repeat — must be classified as one of:

- **Cross-family.** The failure mode would apply to any future generator
  in this programme regardless of operation family. Examples: oracle
  uniqueness (invariant 1, sub-clause added after CLUTRR-v2's "valid-but-
  not-unique" findings); codebook decorrelation (invariant 1, sub-clause
  added after the parallel-ordering heuristic exploit); silent
  downward-override of declared minimums (CLUTRR-v2 contract §5.6, but
  the class of "override that surfaces nothing" generalises).
- **Family-specific.** The failure mode is bound to a particular
  operation family's structure and would not arise in others. Examples:
  the `e_NN(P0, P1) → e_NN(P1, P0)` endpoint-swap risk is specific to
  graph-edge renderers; a parallel-ordering exploit on coded
  vocabularies is specific to families that emit coded answers.

Cross-family findings are promoted into this document, the shared
red-team checklist, or eventually shared primitives. Family-specific
findings are promoted into that family's manifest contract, validator,
or launch gate, but not into cross-family doctrine unless later
evidence shows they generalise.

### A.2 Promotion targets

A cross-family finding lands in exactly one of:

1. **An invariant in this document.** When the failure mode is broad
   enough that a single sentence pins it for every generator. Example:
   the uniqueness sub-clause added to invariant 1.
2. **The "Red-Team Review Checklist" or its "Suggested probes" lists
   above.** When the failure mode is best caught by a specific probe
   that every family's red-team should run. Example: the
   "label-vocabulary-in-premise" probe that would have caught Phase E1's
   30-second pandas-one-liner failure.
3. **A shared validator / freezer primitive** in a `shared/` area
   that's only created when a second family build forces it. Until
   then, cross-family code patterns live in the first instance (CLUTRR-v2)
   and a Cross-references entry below points at them as the reference
   implementation.

A family-specific finding lands in exactly one of:

1. **That family's manifest contract.** Example: CLUTRR-v2's per-row-class
   field-path table (the CLUTRR-v2 manifest contract §4.1) closes the
   "uniform row fields assumed" failure mode found in v8.
2. **That family's launch-gate spec or validator code.** When the gate is
   too implementation-specific to belong in prose.

### A.3 The non-silent-drop rule

A future generator may not silently drop a previously promoted gate. It
must either:

- **Inherit it** — the gate runs unchanged on the new family's artifacts.
- **Adapt it** — the gate runs in a family-modified form, and the
  family-spec names the modification and why.
- **Explicitly justify exemption** — the family-spec carries a written
  claim, citable in red-team review, that the underlying failure mode
  cannot arise in this family. Example: a family whose answer space has
  zero vocabulary overlap with its premise vocabulary may exempt itself
  from the "label-vocabulary-in-premise" probe; the justification must be
  written down.

A new family that does none of these and ships without the gate is
treated as a regression on this document. The promotion record below
keeps the obligations enumerated.

**Version-succession / family-crossing precondition (how you find the gates to inherit).**
The inherit/adapt/exempt obligation is only enforceable if you first
*enumerate* the prior build's gates correctly. When a build continues or
succeeds a prior validated build — a version succession (vN → vN+1) **or** a
family crossing (Appendix-B B.1→B.2, the more silent-drop-prone kind, where a
gate's *mechanism* changes though its *obligation* does not) — the inheritance
baseline is
the prior build's **validator + launch-gate inventory, enumerated from its
source**, cross-checked against this document's invariants and the §A.4
record — **never the new spec's "deliverables" list**, which is
necessary-not-sufficient (it names what is new, not the standing inventory).
Re-deriving the inventory from the spec is the precise mechanism by which a
promoted gate gets silently dropped: the CLUTRR-v3 freezer was built from
the v3 spec's deliverables and dropped v2's entire engine-verification layer
(every `row_coverage` count recomputed against the engine + sealed codebook)
plus its held-out heuristic-baseline gate — an §A.5 violation at scale,
invisible because the build passed its own (presence-only) gates. The full
build→test→red-team→repair→re-freeze process that prevents and recovers from
this is specified in the build-and-red-team protocol; read it before
continuing any build handed over by a dispatch.

### A.4 Promotion record

Every promotion is appended here with a one-line entry naming (a) the
failure mode, (b) the originating build, (c) where it was promoted to.
Future builds consult this record to know which gates they inherit.

| # | failure mode | originating build | promoted to |
|---|---|---|---|
| 1 | Oracle returns valid-but-not-unique answers; freezer ships ambiguous claim-bearing rows | CLUTRR-v2 red-team round 0 | Invariant 1 sub-clause "unique answer, not merely valid answer" |
| 2 | Coded vocabularies in parallel orderings let a heuristic exploit `last-e_NN → a_NN` at 27.9% accuracy | CLUTRR-v2 red-team round 0 | Invariant 1 sub-clause "decorrelated coded vocabularies"; CLUTRR-v2 `v2_codebook` decorrelation gate |
| 3 | Cheap pandas-one-liner probe ("does gold appear in premise") not on red-team checklist; Phase E1 misdiagnosed as substrate failure | Phase E1 diagnostic | Red-Team Review Checklist §"Suggested probes" `Stress probes` + `Anything else` paragraphs |
| 4 | Freezer overwrites the sealed codebook; manifest also clobbered | CLUTRR-v2 round 1 (Codex round-1 finding B2) | CLUTRR-v2 the family manifest contract §7 "reference-not-emit" + atomic-write discipline (family-specific, but the **pattern** — sealed-artifact-reference-not-re-emit — is cross-family-applicable and will land in `shared/` once forced) |
| 5 | Same-shape-for-everything manifest lets `pair_selection` leak into codebook manifests | CLUTRR-v2 round 1 | CLUTRR-v2 the family manifest contract §4 per-artifact-class forbidden-fields table |
| 6 | Standing deferrals can be silently absent from manifests, under-restricting paper-side claims | CLUTRR-v2 round 7 | CLUTRR-v2 the family manifest contract §5.5 `release_class` required-deferrals map; pattern of "release-class gates standing restriction" is cross-family-applicable |
| 7 | `validate_manifest` crashed on non-Mapping root / wrong-type containers instead of producing Findings | CLUTRR-v2 slice-2 review | CLUTRR-v2 validator's top-level type-guard layer; pattern of "type guards as a layer before deep validation" is cross-family-applicable |
| 8 | Path-traversal in `codebook_reference.path` could redirect sha-check at non-canonical files | CLUTRR-v2 slice-2 review | CLUTRR-v2 validator's `_check_canonical_path`; pattern of "canonical-relative-only + traversal rejection" is cross-family-applicable for any family that names on-disk artifacts |
| 9 | Missing `repo_root` silently skipped sha verification while `has_blocker()` returned False | CLUTRR-v2 slice-2 review | CLUTRR-v2 validator's `allow_offline=False` fail-closed default; pattern of "verification-skipped is a blocker unless inspection mode is explicitly requested" is cross-family-applicable |
| 10 | Held-out transformed eval sides had no structured-chain synthesis, so the training service never saw the edited-graph distribution it was later judged on | CLUTRR-v2 Branch A failure topology | Invariant 5 sub-clause "transformed-side trainability"; CLUTRR-v2 must add perturbed-graph chain synthesis before claiming curriculum coverage of edited graphs |
| 11 | A decontamination over-dedup silently collapsed the claim partition to ~12% of its true size; the wrong count was reported as "claim infeasible" and rationalised as "honest" because it matched a "do not manufacture power" prior — a self-inflicted negative result trusted straight from the pipeline that produced it | CLUTRR-v3 freezer (2026-05-29) | Red-Team Review Checklist §"Adversarial questions" `Self-inflicted block` (reproduce any infeasibility/under-yield/collapse by an independent second computation on the raw data; require a worked drop-example; loud-warn on >50% partition drops); embodied in `freeze_clutrr_v3_release.py` large-drop warning — cross-family-applicable to any yield-reducing filter |
| 12 | A successor build (CLUTRR-v3) built from the new spec's "deliverables" list silently dropped the prior build's entire validated engine-verification layer + heuristic gate, because the spec enumerates what is new, not the standing gate inventory; the build passed its own presence-only gates and looked finished | CLUTRR-v3 freezer (2026-05-30) | §A.3 "version-succession precondition" (inherit the prior build's validator/launch-gate inventory enumerated from code, never the spec's deliverables); Red-Team Checklist §"Adversarial questions" `Version-succession gate drop`; the build process that prevents/recovers it promoted to the build-and-red-team protocol — cross-family-applicable to every vN→vN+1 succession |
| 13 | A generator-exposed surface-variation axis (fact order) was not absorbed by the template-key firewall — fact-order paraphrases of one proof straddled train↔claim while the firewall reported 0 overlap (27 realized, independently confirmed) | Generator-backed CLUTRR probe (2026-05-31) | Invariant 3 sub-clause "surface variation absorbed by split identity"; `synthetic_generator.proof_group_key` + probe zero-straddle gate — cross-family |
| 14 | **Superseded by #16.** A `computed_unexpressed` factor was claimed present on the actual rival boundary because collapse-`son` vs true `niece/nephew` was 1.0 decodable within the held-out slice. A4 then repaired it with a directed margin (`son > niece/nephew`) and failed; A5 tried frozen expression and failed. The valid lesson retained here is that a boundary map is not itself a repair and a contaminated 18-way surface is not automatically adequate. The invalid part was treating within-slice rival-local `D` as proof that the model learned the operation. | CLUTRR operator A4/A5 (2026-06-06), superseded by cross-region transfer probe (2026-06-07) | Keep as historical near-miss; replaced by invariant #16 and the diagnostic transfer protocol §5 transfer gate |
| 15 | Readout repair has two independent axes: geometry stationary vs moving, and readout fresh vs pre-calibrated. A readout-repair arm that warm-starts from an existing checkpoint and unfreezes the substrate while **keeping the checkpoint's pre-calibrated readout** is the Condition-2 regime: the pre-fit projections miscalibrate faster than they re-learn under the moving geometry and collapse to a degenerate equilibrium; verified 0% across three configs, not rescued by low LR (tested 20×, 1×, 0.5× model LR). A fresh readout is necessary for any moving-geometry fallback, but it is not sufficient to justify one when the factor is already transferable; when transfer fails, the question is geometry/operator formation. | CLUTRR A4/A5 analysis (2026-06-06), grounding the two-constraint stationary-vs-moving readout analysis Condition 2 | [`Quantitative-Symbolic-Dynamics` (`OPERATOR_ALGEBRA.md`)](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics) "The repair regime: geometry status × readout status"; the build-and-red-team protocol §8 Condition-2 red-team gate; qualifier on invariant 7's joint-repair prescription — cross-family |
| 16 | Within-slice decodability is not evidence that a model learned an operation. CLUTRR `son` was decodable inside train support and inside held-out support, but train-fit `son` vs `niece/nephew` scored held-out collapse-`son` at 0.000, and held-out-fit scored train `son` at 0.000. That is memorization / overfit to dataset patterns, not a learned `son` concept. The freeze-vs-build gate must therefore use cross-region transfer `T_k(S_train -> S_claim)` on the actual top-wrong rivals. If transfer fails, stop calling it `computed_unexpressed`; build geometry/operator formation with oracle support that forces transfer. | CLUTRR A5 cross-region son probe (2026-06-07) | Invariant 7 transfer certificate; the diagnostic transfer protocol §5; [`Quantitative-Symbolic-Dynamics` (`OPERATOR_ALGEBRA.md`)](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics) repair regime; the build-and-red-team protocol discernment contract — cross-family |
| 17 | A deterministic gate checked coverage of a human-declared projection of the discernment surface and passed, while the algebraic factor that actually discriminated the claim (`anchor_branch_role`: ego's child vs ego's sibling's child) was never derived or gated. "Complete" silently meant "complete relative to the declaration," not complete relative to the operation algebra. | CLUTRR A6 surface-coverage repair (2026-06-07), corrected by derived discernment-surface gate `clutrr_son_vs_nibling_complete_discernment_surface_v1` | Invariant 7 "Universal discernment-surface derivation"; [`Quantitative-Symbolic-Dynamics` (`OPERATOR_ALGEBRA.md`)](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics) factor-complete discernment; the build-and-red-team protocol checker-vs-deriver red-team; operation-rung validator requires `discernment_factor_derivation` — cross-family |
| 18 | Pod→external preservation by hand-typed `rsync`: a GNU `--append-verify` flag run against macOS openrsync (2.6.9-compat) failed instantly (rc=1) and a retry loop hammered the invalid command 65× while a truncated ledger sat in the destination looking official ("scp happened" mistaken for "preserved"). | LogiQA address-discernment preservation (2026-06-07) | `scripts/artifact_sync.py` transfer gate (capability probe; no-retry on tool errors; `.incoming` quarantine; size+sha+parse postcondition; `sync_report.json`) + `scripts/test_artifact_sync.py` + the artifact-integrity transfer gate transfer-gate entry — cross-family |
| 19 | A manual claim eval selects its scoring surface from a module default rather than the launch manifest, so a one-off `full_battery`/ledger run silently scored the wrong surface (`surface_m_blind_v2` instead of the manifest-pinned `…addrcmp_v1`) — the surface a claim is read on was unbound. | LogiQA address-discernment eval (Codex `c871ce1` + Opus ledger half, 2026-06-07) | `dispatches/logiqa_step5_pod/claim_eval_manifest.py` — claim evals bind to the manifest surface by path + on-disk-**re-hashed** sha or fail closed (`--smoke`/`LOGIQA_STEP5_EVAL_SMOKE` the only opt-out; surface sha written into the output); wired into `full_battery_eval.py` + `pod_eval_loop_logiqa_step5.py` + `full_battery_address_ledger.py`; negative tests in `test_logiqa_step5_pod_kit.py` + `test_logiqa_address_ledger.py` — cross-family |
| 20 | A "complete" operation-space report was derived from a parallel, hand-rolled implementation of the family semantics, then validated against itself. It over-generated invalid CLUTRR cells, carried an alphabet drift (`EDGE_RELATIONS` vs the oracle edge set), and could still look mathematically complete because the gate never re-ran the registered oracle. | CLUTRR symbolic-operation deriver hardening (2026-06-09) | `operation_space_equivalence`: every launch-level `symbolic_operation_space_report` must set-equal a fresh registered-oracle image; over-generation, under-generation, missing oracle provenance, divergent alphabet/composition/projection rules, and rows outside the oracle image block. Promoted to [`Quantitative-Symbolic-Dynamics` (`OPERATOR_ALGEBRA.md`)](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics) oracle-equivalence obligation and QSD `OPERATOR_ALGEBRA.md` Completeness Invariant — cross-family |

The record is append-only. A finding that's later judged not cross-family
gets a strikethrough but stays in the table — the original judgment is
the evidence of how the call was made.

### A.5 The non-deletion principle

Once a gate is promoted, the responsibility to maintain it is permanent
unless the contract revision that drops it is explicitly written and
red-team-reviewed. Quietly removing a gate from a future family's spec
because "it didn't apply" without an A.3 exemption is the regression
mode this appendix is designed to make impossible.

---

## Appendix B: Operation-Family Taxonomy

The programme's generators sort into two families plus a shared
governance layer. The taxonomy is descriptive, not prescriptive — it
records the pattern that emerged across the first instance and is named
here so the second instance has a target to inherit from.

### B.1 Operational symbolic generators

CLUTRR, RuleTaker, ProofWriter, OWA variants. Characteristic shape:

- The training and eval surfaces are generated from a verified symbolic
  oracle (kinship graph, Horn-rule closure, modus-ponens chain).
- Perturbations are algorithmically constructible; pair-flip is a
  first-class mechanism signal.
- Coded vocabularies are common (`a_NN`, `e_NN`, `p_NN`); decorrelation
  invariants apply.
- The structured chain is the oracle's emission; the rendered surface is
  the model's view; chain replay grounds the two together.

CLUTRR-v2 is the reference implementation. RuleTaker / ProofWriter / OWA
inherit its validator/freezer/codebook/oracle pattern; they specialise
the oracle (Horn closure rather than kinship graph), the rendering
discipline (rule statements rather than family-prose facts), and the
perturbation taxonomy (rule-flip rather than edge-flip).

### B.2 Corpus extraction generators

BoolQ, LogiQA, future Wikipedia or domain-specific extraction tasks.
Characteristic shape:

- The training/eval surface starts as natural-language corpus material.
- Extraction is LLM-proposed plus symbolic verification; the extractor
  is a high-precision filter that rejects most proposals.
- Four artifact-level statistics are first-class output: proposal yield,
  verification pass rate, balance coverage, leakage rate.
- The oracle is a fact-check verifier (BoolQ) or logical-form verifier
  (LogiQA), not a closure system.

BoolQ is the planned reference implementation for this family. The
manifest contract pattern transfers (codebook → corpus-tokenization
provenance, row coverage → extraction-verification coverage,
claim_restrictions → unchanged), but the row-coverage pipelines look
different: structured-metadata still applies, but rendered-prompt is
"passage-grounding" and chain replay is replaced by "verifier-replay-
against-extracted-fact."

### B.3 Shared governance layer

Cross-cutting concerns that apply to every family:

- This document (Principles).
- Manifest validator + freezer patterns (currently CLUTRR-v2; will
  promote to `shared/` once BoolQ forces the abstraction).
- Red-team checklist and probe registry.
- `claim_restrictions` vocabulary scaffolding (code/scope discipline,
  details schema discipline, condition-triggered vs standing-deferral
  kinds, release-class required-deferrals).
- Progressive widening protocol (invariant 9).
- Launch-gate reporting conventions (`blocker` / `claim_restriction` /
  `diagnostic_only` vocabulary; written red-team report format).
- Failure-to-gate promotion (Appendix A).

### B.4 Reference implementation, not framework

The discipline of invariant 8 ("build instances precede frameworks")
applies to the family taxonomy too. CLUTRR-v2 is the **reference
implementation**, not the universal framework. A second-family build
(BoolQ or RuleTaker/ProofWriter) copies the validator's structural
patterns — Finding / Disposition vocabulary, the dispatch layer,
type-guard ordering, vocabulary closure, sha discipline, atomic write
— but specialises the family-specific pieces. The framework crystalises
through the second concrete build, not through speculation.

A future implementer reading this document for the first time should
treat the Cross-references list below as the practical entry point.
Start with the CLUTRR-v2 reference implementation map: it names the
living generator / validator / freezer / QA body that a future bench
will mutate. The manifest contract + validator then show the reusable
patterns in their precise family-specific form, and the appendix A.4
promotion record names which patterns to inherit.

---

