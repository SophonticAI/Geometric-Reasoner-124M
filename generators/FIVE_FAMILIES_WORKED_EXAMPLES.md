# The Five Public Bench Families, Worked the Way the Model Sees Them

This document does one thing: it shows you, with real records pulled from the
actual data files, exactly what each of the five reasoning benchmarks asks the
model to do — the question as a single block of text, the answer it must
produce, and the *operation* it has to perform in between. Then it shows how we
turned the first family (RuleTaker) into a "staged curriculum" the latent
reasoner can actually learn from.

No prior knowledge is assumed. Every technical term is defined the first time
it appears. Nothing about the operations is softened — a relation-composition
chain is still a relation-composition chain here; it is just explained instead
of named and dropped.

The sections are ordered the way the research programme will actually take
them on (the "frontier order"), starting with the cleanest and ending with the
two that may not have a clean answer at all: **RuleTaker → ProofWriter →
CLUTRR → BoolQ → LogiQA**.

> **The frontier as a sequence of reasoning operations** (every term is
> defined later; this box is just the map):
> - **RuleTaker** — positive rule-chaining. Steps are *locally* licensed; the
>   ladder is clean. This is the validated operation everything else is read
>   against.
> - **ProofWriter** — adds negation-as-failure: a conclusion whose warrant is
>   the *global absence* of a derivation, not a local presence. The gap is
>   whether absence can be carried in the latent geometry.
> - **CLUTRR** — relation composition. Soundness *and* locality are given by
>   construction, so it isolates one variable: can the schedule carry a
>   composition (relation-rewrite) step rather than a fact-accumulation one.
> - **BoolQ / LogiQA** — where a single family-wide operation breaks down
>   (BoolQ often one-hop with nothing to ladder; LogiQA heterogeneous). The
>   document analyses why and what the principled fallback is.

---

## How the model sees *any* of these (read this first)

Every family, underneath its surface differences, is delivered to the model in
the same shape. The model is given **one string of text** that contains some
background information (call it the *premise*) and a *question*. It is also
given a small fixed list of allowed answers (the *choices*) — for example
`[" True", " False"]`. It must reply with **exactly one** of those choices and
nothing else. It does not get to write an essay; it emits one answer token.

So the entire skill being tested is: *can the internal computation that
happens between reading the premise and emitting that one token actually carry
out the reasoning the question requires?* There is nowhere to hide. A model
that has memorised surface patterns but cannot do the operation will land on
the wrong token.

**How a family is scored — the "flip" test.** We do not just check whether the
model gets one question right (it could be right by luck, or by a shortcut).
Instead each test item is a *pair*: an original question, and a near-identical
*perturbed* copy in which one load-bearing fact has been changed so that the
correct answer **flips** to a *different* one of the allowed choices. What
"flips to" means depends on the family: binary families flip `True`↔`False`
(or `yes`↔`no`); CLUTRR flips from one of its 18 relationship labels to
another; LogiQA flips from one of `A/B/C/D` to another. A model is only
credited if it gets **both** members right — the original *and* the perturbed
one. This is the `strict_pair_flip` metric. Getting the pair right by accident is very unlikely,
so a high flip score is strong evidence the model is actually tracking the
fact that matters, not pattern-matching the surface. Here is a real RuleTaker
pair, verbatim from
`ruletaker/pairs/ruletaker_equivalent_validation_depth3_natural_cwa_pairs_v1.jsonl`:

```
ORIGINAL
  premise:  Charlie is blue. Charlie is cold. Dave is quiet.
            If someone is big and quiet then they are round.
            Big, rough people are round.
  question: Charlie is cold.
  answer:   True

PERTURBED  (one fact flipped: "Charlie is cold." -> "Charlie is not cold.")
  premise:  Charlie is blue. Charlie is not cold. Dave is quiet.
            If someone is big and quiet then they are round.
            Big, rough people are round.
  question: Charlie is cold.
  answer:   False
```

The model passes this pair only if it answers `True` to the first and `False`
to the second. That is the bar everywhere below.

---

## 1. RuleTaker — positive rule-chaining (the cleanest end)

**The operation.** You are given a set of plain facts and a set of *if-then
rules*. You must determine whether a queried statement is forced to be true by
repeatedly applying the rules to the facts. This is called **forward
chaining**: start from what you know, apply every rule whose "if" part is
already satisfied, write down the new facts that produces, and repeat until
nothing new can be derived. The query is `True` if it shows up in that derived
set, and `False` otherwise. (The local RuleTaker rows *can* contain explicit
negation in facts and rules — e.g. "Gary is not furry" — so RuleTaker is not
"positive-only". What makes it the simplest case is narrower: it is forward
chaining over **explicit literals you are told**, and it does not turn the
*failure* of a proof into a conclusion. Concluding something *because a search
came up empty* — negation-as-failure — is exactly the operation RuleTaker does
**not** centre and ProofWriter does. That, not the absence of negation, is the
real difficulty step between §1 and §2.)

**What the model literally sees** (real record, RuleTaker standard rail,
`ruletaker/standard/...cwa_standard_v1.jsonl`):

```
premise:  The cat chases the cow. The cat is big. The cat is cold. The cat is
          green. The cat is red. The cat is rough. The cat needs the cow. The
          cat visits the cow. The cow chases the cat. The cow is big. ... 
          If someone chases the cow and the cow visits the cat then they chase
          the cat. If someone is big and they chase the cat then they visit
          the cat. If someone visits the cat then they need the cat. ...
question: The cat needs the cat.
choices:  [" True", " False"]
answer:   True
```

**Why the answer is `True` — the chain the model must internally perform.**
None of the given facts says "the cat needs the cat" directly. It has to be
*derived*:

1. The cat chases the cow, and the cow visits the cat → (by the rule
   "if someone chases the cow and the cow visits the cat then they chase the
   cat") **the cat chases the cat**.
2. The cat is big, and the cat chases the cat → (by "if someone is big and they
   chase the cat then they visit the cat") **the cat visits the cat**.
3. The cat visits the cat → (by "if someone visits the cat then they need the
   cat") **the cat needs the cat**.

Three rule applications, each consuming the output of the previous one. The
query appears in step 3, so the answer is `True`. The number of chained steps
needed is the item's *depth* (this one is depth-3). A model that can only do a
one-step lookup will fail anything past depth-0.

### What we actually ran on RuleTaker, and what it achieved

RuleTaker is **finished**, and it is the result the rest of the programme is
built on. The full mechanism (how the steps are manufactured and then taught)
is the long section near the end of this document; this short summary just
states the outcome in plain terms so later sections have a concrete success to
point back to.

**What was done.** Each RuleTaker problem was paired with a correct
step-by-step solution produced by a small, provably-correct logic program (the
oraclization, explained at the end). The model was then trained with those
written steps *withdrawn from the text one at a time*: first it sees every
step, then the first step is removed and it must supply that step itself, then
the first two, and so on.

The crucial thing is *what the model is forced to grow* when a step is removed.
It is not memorising the missing sentence and replaying it silently. With the
explicit text gone, the only way to still reach the right answer is to hold the
whole derivation as a single connected shape in the model's continuous internal
space — a geometry in which "the cat chases the cow", the rule that fires on
it, and the conclusion three steps later are positions and directions that fit
together, not a list of copied tokens. Each withdrawn step pushes more of the
chain into that one coherent structure. By the end, a multi-step proof is being
carried as one self-consistent geometric object the model navigates in a fixed
small workspace, **not** as a longer and longer string of discrete reasoning
words. (Independently confirmed elsewhere in the programme: that fixed
workspace holds 10–12-link reasoning with no extra slots — the chain is encoded
*holistically*, not one-slot-per-step.)

**How well it worked.** Recall the scoring rule from the top: a problem only
counts if the model gets *both* the original and the one-fact-changed version
right (the "flip" score), so luck and shortcuts score near zero. An untrained
model scores about **0.004** here. The same faithful step-by-step solutions,
shown as plain text *without* the gradual-internalisation training, never get
past about **0.45–0.48**. With the gradual-internalisation training, the score
climbs from near zero to a **peak of 0.990** partway through and settles at
**0.910** by the end of the run — essentially mastery of the operation under
the strict both-must-be-right test. (The score wobbles down and back up along
the way for a mechanical training reason described later; the shape of the
climb, not any single point, is the result.)

**The controlled proof, and why it overturns a standard assumption.** We ran a
second training, identical in every single respect — same starting model, same
problems, same correct solutions, same length, same everything — with exactly
one change: the step-withdrawal was switched **off**, so the model just kept
reading the full written solution the whole time. That second run sees *more*
explicit reasoning text than the first, for longer. It still finished at
**0.455**, barely half, and the withdrawal run beat it at every comparison
point after the early warm-up.

This is the result, and it cuts against the prevailing assumption that
reasoning ability is essentially *more discrete reasoning text plus more
scale*. Here the same correct reasoning, supplied as explicit step-by-step text
the whole time, simply does not become the capability — at this model size it
plateaus near chance-corrected baseline. The capability appears only when that
text is taken *away* and the model is forced to reorganise the derivation into
a single coherent geometry in its continuous internal space. So the
load-bearing ingredient is not the visible reasoning tokens and not raw scale;
it is a holistic structure self-organising in latent space, *triggered* by the
curriculum rather than copied from it. Spelling more reasoning out in tokens is
exactly what the failing run did. That is a direct, controlled refutation of
the "just scale it and let it write out more steps" picture, on this operation
at this size.

**The new skill did not cost the old ones.** The six prior skills were
re-tested afterwards: five still perfect, the sixth nearly so — while the
no-withdrawal run had degraded several of them. The same substrate carries the
new operation *and* the prior ones. That is the conceptual fact ProofWriter
then builds on: not "can a single operation be acquired" but "can operations
be *accreted* onto an already-populated geometry."

---

## 2. ProofWriter — the same machinery, plus "what cannot be proven is false"

**The operation.** ProofWriter uses the *same* fact-and-rule format as
RuleTaker and the *same* forward-chaining engine. The genuinely new thing — the
reason it is the next step up, not just "more RuleTaker" — is **negation-as-
failure under the closed-world assumption**.

The *closed-world assumption* (CWA) is the rule: *if a statement cannot be
derived from everything you were given, treat it as false.* "Negation-as-
failure" is the act of concluding "X is false" **because the attempt to prove X
failed**, not because anyone told you X is false. This is a real, distinct
reasoning operation: a search that comes up empty is itself the justification
for a conclusion. RuleTaker never needs this; ProofWriter is centred on it.

**What the model literally sees** (real record, ProofWriter standard rail,
`proofwriter/standard/proofwriter_train_natural_owa_standard_v1.jsonl`):

```
premise:  Anne is blue. Anne is not furry. Anne is green. Anne is nice.
          Anne is rough. Anne is not young. Dave is blue. Dave is furry.
          Dave is not smart. Fiona is not blue. ... If Fiona is furry then
          Fiona is blue. All rough, green things are blue.
question: Anne is not smart.
choices:  [" True", " False", " Unknown"]    (local file is 3-way / "OWA")
answer:   Unknown
```

**Why this is the hard case.** Nothing in the premise says whether Anne is
smart or not. No rule lets you derive "Anne is smart," and no rule lets you
derive "Anne is not smart." The forward-chaining search for *both* comes up
empty. Under the *open*-world labelling shipped in the local file, that
honestly-unknown state is the third label, `Unknown`. Under the *closed*-world
assumption the programme actually trains on, you instead resolve it by
negation-as-failure, and — this is the subtle part — **the answer depends on
how the question was phrased**:

- A *plain* question like "Anne is smart": it cannot be derived, so under the
  closed-world assumption it is **False**.
- A *negated* question like "Anne is **not** smart": "Anne is smart" still
  cannot be derived, so it is false — which makes "Anne is not smart"
  **True**.

So the very same un-derivable situation produces `False` for one phrasing and
`True` for the opposite phrasing. Getting that direction right *every time* is
the whole ProofWriter skill, and it is exactly the kind of step that is easy to
state as a final answer but hard to lay out as a clean reasoning step — which
matters a lot for staging (see the last section).

### Why this is a building block for "knowing what you don't know"

This is worth dwelling on, because a small detail of this benchmark connects
directly to one of the most-discussed weaknesses of today's large language
models.

The recurring failure of current models is usually not that they cannot reason
— it is that they will not *stop*. Asked something that does not actually
follow from the information they were given, they tend to produce a confident
answer anyway, rather than registering that nothing settles it. The missing
move is exactly this: *"I checked everything I was given, nothing forces an
answer here — and that emptiness is itself my reason for what I say next."*
Treating a search that comes back empty as a *result*, instead of as a cue to
make something up, is precisely the operation defined two paragraphs above:
concluding something **because the attempt to prove it failed**. ProofWriter is
the smallest clean training ground for that move, because the logic engine
marks exactly when concluding-from-failure is and is not allowed, so the model
is drilled on the real thing rather than a vibe.

But two different things hide under "knowing what you don't know," and keeping
them apart is the interesting part:

1. **"False because I could not prove it" is a confident claim, not a shrug.**
   Under the closed-world assumption the engine *commits*: it could not be
   derived, therefore it is false (or, if the question was phrased as a
   negative, therefore that negative is true). That is a strong, specific
   conclusion drawn *from* the failed search — not the model declining to
   answer.
2. **Genuine "I don't know" is different**, and it is the third label —
   `Unknown` — that the ProofWriter file actually ships (the Anne example
   above is labelled `Unknown`). That is the *other* skill: refusing to assert
   either way when you are *not* entitled to assume you were told everything.
   The programme trains the first kind now, because the model only handles
   two-way True/False answers today; the genuine three-way `Unknown` version
   is deliberately left for later, and it is the natural follow-up experiment
   if the first kind succeeds.

So ProofWriter turns the vague slogan "models should know what they don't know"
into two concrete, machine-checkable skills: (a) soundly concluding *false*
from a failed proof when you may assume you were told everything — trainable
now; and (b) suspending judgement when you may not — trainable next. The reason
this matters more than a prompting trick: if the staged withdrawal forces "I
searched, found nothing, therefore…" to become *part of the coherent latent
geometry the model reasons through* — a structural move it performs — rather
than a cautious phrase it learned to say, then disciplined non-assertion stops
being a style imitated at the surface and becomes something the model's
internal representation actually does. That is a stronger claim than "the model says 'I'm not
sure' more often," and it is the reason ProofWriter is not merely "harder
RuleTaker": it is the first family that touches *disciplined non-assertion*.
(This is a thread worth its own longer discussion.)

### Staging a negation-as-failure derivation, and the actual gap

This is the analytically interesting part, and it is about the *shape of the
reasoning*, not about how a run is set up.

**Why RuleTaker's ladder was clean.** Every RuleTaker step is *locally
licensed*: an "Apply rule" step is justified entirely by facts that are already
established a few lines above. You can point at two prior lines and say "these,
through this rule, give the next line." The warrant of each rung is
self-contained, and the rungs have an obvious dependency order. That locality
is *exactly why* the derivation ladders cleanly and why withdrawing the
earliest still-textual step is well-defined: the thing being withdrawn has a
crisp, local meaning the geometry can absorb.

**Why a closed-world conclusion is structurally different.** A
negation-as-failure step is not locally licensed. "Anne is not smart" is true
not because some facts in front of you produce it, but because *no fact and no
rule, in any combination anywhere in the theory, produces "Anne is smart."*
Its warrant is a **global, meta-level property of an exhausted search** — the
absence of any derivation — not the presence of two supporting lines. A
positive step asserts *presence* ("from these, this follows"); an NAF step
asserts *exhaustive absence* ("from everything, nothing follows, therefore the
negation"). You cannot point at two prior rungs and read it off them.

**So the staging problem is sharp.** A withdrawal schedule climbs a ladder of
monotone, locally-grounded rungs. An absence-based conclusion is not naturally
such a rung at all — it is a statement *about* the whole preceding search. To
make ProofWriter stageable, the oraclization has to *manufacture a rung out of
a meta-fact*: the closed-world conclusion must be emitted as its own discrete
step that (i) names the **specific atom that failed to derive** — not "the
query", because for a negated question the query does *not* fail; the
underlying positive atom does — (ii) states the closed-world principle on that
atom, and (iii) sits *after* the exhausted positive-chaining attempts so the
rung reads as resting on the failed search rather than materialising from
nowhere, with (iv) the polarity correct (plain question that fails → False;
negated question whose positive atom fails → True). An NAF conclusion that is
merely stamped on the final line as a verdict is *sound but is not a rung*: it
is precisely the §3.5 "correct but not climbable" failure in its sharpest
concrete form, and a withdrawal schedule has nothing to grip.

**The genuinely open gap — what ProofWriter actually tests.** Manufacturing the
rung makes the chain *look* climbable. But recall what staging does: the
positive-chaining steps get withdrawn into the latent geometry. The NAF rung's
entire justification is "the search for the positive atom came up empty" — and
the trace of that exhausted search is exactly what is being pushed into the
geometry. So the open question is whether **absence can live in the latent
geometry**: can the self-organised structure represent "this region was
searched and is empty" densely enough that the NAF step is a *grounded*
structural move — or does latentising the positive search dissolve the very
trace the NAF step depends on, leaving the model to emit the closed-world
verdict as an ungrounded surface reflex? RuleTaker could never pose this
question: all its rungs are presence-based, and presence is what geometry
obviously encodes. ProofWriter is the first family whose staging hinges on
whether *the absence of a derivation* can be carried as a shape. That is the
real gap — and it is the same gap, one level up, as the epistemic-humility
point above: "I searched and found nothing" only becomes a reasoning operation
if the "found nothing" is itself represented, not assumed.

**A second, cleaner distinction the operation forces.** The closed-world
assumption converts an honest "Unknown" into a committed True/False by
polarity. Conceptually that means ProofWriter-under-CWA trains the
*commit-from-an-exhausted-search* operation — and **not** the
*withhold-because-the-world-may-be-open* operation. Those are two different
epistemic moves, not an easy and a hard version of one. CWA isolates the first.
The genuine three-way `Unknown` is the second, distinct operation; it is a
separate later target, not merely a noisier dataset. This is the (a)/(b) split
from the epistemic-humility note made operational: ProofWriter is the bench's
clean handle on (a), and it deliberately does not touch (b).

---

## 3. CLUTRR — composing family relationships along a chain

**The operation.** You are told a short story that mentions several people and
some of the family relationships between them. You are asked for the
relationship between two specific people who are **not** directly linked in the
story — you have to *compose* the chain of relationships that connects them.
"Composition" means: if A is B's sister and B is C's daughter, then A is C's
daughter too; relationships combine along the path. This is graph reasoning:
the people are nodes, the stated relationships are edges, and the answer is the
single relationship label you get by collapsing the path from one queried
person to the other.

**What the model literally sees** (real record, CLUTRR test rail,
`clutrr/standard/clutrr_gen_train23_test2to10_test_standard_v1.jsonl`):

```
story:    [Rosa]'s sister [Evelyn] was trying on new make-up that [Rosa]'s
          daughter [Annie] bought for her as a gift. [Stephen] sat with his
          daughter, [Annie], for ice cream at a local shop. [Stephen]'s
          daughter, [Margaret], made a dinner for her sister, [Lisa].
question: relationship of ('Evelyn', 'Lisa') ?
choices:  [aunt, brother, daughter, ... niece, sister, son, uncle]  (18 labels)
answer:   niece
```

**Why the answer is `niece` — the composition the model must perform.** No
sentence says "Evelyn is Lisa's niece." It has to be assembled from a five-link
chain (this is the dataset's own gold derivation, read bottom-up):

1. Stephen's daughter Margaret, and Margaret's sister Lisa → Stephen's daughter
   **Lisa**.
2. Annie's father Stephen, and Stephen's daughter Lisa → Annie's sister
   **Lisa**.
3. Rosa's daughter Annie, and Annie's sister Lisa → Rosa's daughter **Lisa**.
4. Evelyn's sister Rosa, and Rosa's daughter Lisa → Evelyn is Lisa's **niece**.

Five relationship compositions, each feeding the next. Note what is *different*
from RuleTaker/ProofWriter: there is no logical question of *whether* the
answer is derivable — CLUTRR's data generator built the story from a known
kinship graph and **hands us the correct chain already**. So CLUTRR is not a
"can we prove it" problem; it is a "can we lay the supplied chain out as
climbable steps" problem. That makes it the clean test of the *ordering* half
of the method, with the *soundness* question removed by construction. That is
why it sits after ProofWriter but is not simply harder than it.

### Analysis of the CLUTRR operation and where its gap actually is

CLUTRR has not been started; this is analysis of the operation, not a recipe.

**The operation's step shape.** Each reasoning step composes two adjacent
relations into one: *X is Y's sister* and *Y is Z's daughter* give *X is Z's
niece*. That is a **local** step in exactly RuleTaker's sense — its warrant is
two facts already established, combined by one composition rule, yielding one
new fact. So structurally the CLUTRR ladder is the same monotone,
locally-licensed shape that made RuleTaker stage cleanly. There is no
absence-based, global-warrant move here as there is in ProofWriter; CLUTRR's
rungs are presence-based throughout.

**What is given for free, and what is therefore the only gap.** The dataset's
generator built each story from a known kinship graph and ships the complete
correct derivation inside the record. The real one for the Evelyn→Lisa example:

```
[ {('Evelyn','niece','Lisa'): [('Evelyn','sister','Rosa'), ('Rosa','daughter','Lisa')]},
  {('Rosa','daughter','Lisa'): [('Rosa','daughter','Annie'), ('Annie','sister','Lisa')]},
  {('Annie','sister','Lisa'): [('Annie','father','Stephen'), ('Stephen','daughter','Lisa')]},
  {('Stephen','daughter','Lisa'): [('Stephen','daughter','Margaret'),('Margaret','sister','Lisa')]} ]
```

So *both* of the hard properties RuleTaker and ProofWriter had to establish are
already in hand for CLUTRR: **soundness** (the chain is correct by
construction) and **locality** (composition is inherently a two-into-one local
step). Neither is in question. That is the whole point: the only remaining gap
is **orientation**. The supplied derivation is written goal-first — the answer
broken into sub-goals, recursively — while a climbable ladder needs the
reverse: the directly-stated relations first, each composition consuming only
already-available relations, the asked relation last. Turning a goal-decomposition
tree into its forward order is conceptually shallow next to "find and justify
the reasoning," which is why §9.2 of the paper says CLUTRR needs no new oracle.

**The one place real conceptual work remains: composition is gender-conditioned.**
CLUTRR is not pure graph-path-finding. The *same* structural composition yields
*niece* for a female endpoint and *nephew* for a male one; *aunt* vs *uncle*
likewise. So the composition rule is a relation algebra carrying a gender
parameter, not a plain transitive closure. This is the only component an
"oracle" would genuinely compute, and it doubles as the independent soundness
check: a small gender-aware composition table can re-derive the relation from
the directly-stated facts and confirm it against the supplied chain, catching
the records where the dataset is ambiguous (repeated names, more than one path
between the asked pair). Note also that the operation is *graph-structural, not
textual*: CLUTRR scrambles sentence order and uses placeholder names, so the
relation graph — not the prose — is the object being reasoned over; the
narration is just its surface.

**CLUTRR's analytical role.** Because soundness and locality are both given,
CLUTRR isolates a single variable: can the staging schedule ladder a
*supplied* chain purely as an ordering problem, decoupled from finding or
justifying it? It is the controlled probe of the method's ordering faculty
alone — the prerequisite check before the messy families (BoolQ, LogiQA) force
ordering, soundness, and locality to be solved together.

**The CLUTRR-specific open question for staging.** There is one genuine
conceptual unknown, parallel to ProofWriter's absence-gap. A RuleTaker rung
*adds a new propositional fact* to an accumulating set. A CLUTRR rung instead
*rewrites the relation between the same two endpoints* into a more distant one
(transitive composition, not accumulation). Whether the latent geometry that so
cleanly carried fact-accumulation also carries *relation-composition* — a
qualitatively different kind of step — is not established by RuleTaker and is
exactly what CLUTRR would test. That, not the re-ordering bookkeeping, is the
interesting thing CLUTRR is for.

---

## 4. BoolQ — a yes/no question against a real paragraph

**The operation.** You get a real paragraph of encyclopaedic text and a
natural-language yes/no question. You must answer `yes` or `no`. Crucially,
many BoolQ items are not multi-step reasoning at all — they are *find the one
relevant sentence in the paragraph and read the answer off it*. This is a
one-hop reading-comprehension lookup, not a derivation.

**What the model literally sees** (real record, BoolQ standard rail,
`boolq/standard/boolq_train_standard_v1.jsonl`):

```
premise:  Persian, also known by its endonym Farsi, is one of the Western
          Iranian languages within the Indo-Iranian branch of the Indo-
          European language family. It is primarily spoken in Iran,
          Afghanistan (officially known as Dari since 1958), and Tajikistan
          (officially known as Tajiki since the Soviet era) ...
question: do iran and afghanistan speak the same language
choices:  [" yes", " no"]
answer:   yes
```

**Why this family is treated differently.** Answering this needs world/lexical
knowledge (that "Dari" in Afghanistan is a name for Persian/Farsi, the same
language spoken in Iran) and one inference step on top of the sentence — but it
is *not* the kind of long, decomposable, rule-by-rule chain RuleTaker and
ProofWriter are. If a large share of BoolQ is genuinely one-hop, then a model
that already lacks multi-step structure here will not be "fixed" by a staged
reasoning curriculum, because there is little multi-step structure to stage.
This is on record as a *prediction*, not a disappointment: BoolQ is the family
expected to *not* behave like RuleTaker, and that contrast sharpens the result
rather than weakening it.

---

## 5. LogiQA — multi-constraint logic in dense natural language

**The operation.** You get a natural-language scenario that encodes several
interacting logical constraints (conditionals, exclusions, "at least one of",
necessary vs. sufficient conditions), and a multiple-choice question — usually
"which of the following **must** be true?" Answering it requires holding all
the constraints at once and reasoning about what they jointly force, expressed
entirely in ordinary prose rather than a clean fact/rule format.

**What the model literally sees** (real record, LogiQA standard rail,
`logiqa/standard/logiqa2_train_standard_mcq_v1.jsonl`):

```
premise:  A college will select several of six teachers — Liu, Zhang, Wang,
          Ma, Niu, Zhou — to visit abroad, subject to:
          (1) Liu must be sent.
          (2) If Liu is chosen, Zhou must also be chosen, but Zhang cannot be.
          (3) Only if Niu is not chosen can at least one of Wang and Ma be
              chosen.
          (4) If Wang is not chosen, then Zhou is not chosen.
question: If the above is true, which must be true?
          A. Niu not chosen, but Zhou chosen
          B. Liu chosen, but Ma not
          C. Wang and Ma chosen
          D. Neither Wang nor Niu chosen
choices:  [" A", " B", " C", " D"]
answer:   A
```

**Why the answer is `A` — the constraint propagation the model must perform.**
By (1) Liu is in. By (2), Liu in forces Zhou in. By (4) read in contrapositive,
Zhou in forces Wang in. By (3), "at least one of Wang/Ma" is only permitted
when Niu is *not* chosen — and since Wang is in, Niu must be out. So Niu is out
and Zhou is in: option **A** is forced; the others are not. This is several
chained conditional deductions, including a contrapositive — but unlike
RuleTaker there is no uniform engine that produces these steps, and LogiQA
items are heterogeneous (different items need different logical machinery).
That is why LogiQA is the last and least settled family: there may be no single
"oracle" that can mechanically generate a correct step-by-step solution for
every item the way one exists for RuleTaker.

---

## How RuleTaker was turned into a *staged curriculum* (the oraclization)

The four families above describe *what is asked*. This section describes the
one engineering move that made the first family actually *learnable* by the
latent reasoner, and is the template for the rest.

### The problem the curriculum solves

The standard data files only contain a question and a final answer. They do
**not** contain the reasoning in between. But the latent reasoner does not
learn from answers — it learns by being shown reasoning written out as
**discrete, ordered steps**, and then being trained to perform those steps
*internally* instead of writing them out. With no steps in the data, there is
nothing to internalise. We have to *manufacture* a correct, step-by-step
solution for every training item. That manufacturing process is the
"oraclization."

### Step 1: the oracle (a small, provably-correct logic engine)

Because RuleTaker is pure forward-chaining over if-then rules, its reasoning
can be computed exactly by a classical logic program — a **Horn-clause
engine** (`qsd` (`qsd_generators.staged.horn_cwa_owa`)). "Horn clause" is just the technical
name for the "if (these conditions) then (one conclusion)" rule shape these
families use; an engine over them does forward chaining mechanically and is
*sound* — every step it takes is logically valid, by construction. This engine
is the **oracle**: a teacher that cannot confabulate, because it is a proof
procedure, not a language model guessing.

This matters because of a failure we measured directly: the 124M model, asked
to generate its own RuleTaker solutions, produces answer-*correct* chains that
are internally *nonsense* (invented entities, fake predicates). Any teacher
judged only by "did it reach the right answer" would accept that garbage. The
oracle is needed precisely because its steps are sound *as a derivation*, not
just right *as an answer*.

### Step 2: the faithfulness filter

For every training row we parse the premise into facts and rules, parse the
question, and run the engine (`prove(..., mode="CWA")`). We then **keep the row
only if** the engine resolves it soundly **and** the engine's answer matches
the dataset's gold answer. Rows the engine cannot parse, or where its sound
result disagrees with the dataset, are *discarded* rather than patched. The
recipe that does this is
`qsd_generators/staged/horn_cwa_owa.py`. On the RuleTaker train
rail this kept 21,570 of 24,000 rows (~89.9%). The surviving curriculum is
therefore *faithful*: every retained item carries a chain that is a genuine
sound derivation of the genuinely correct answer.

### Step 3: what one curriculum record looks like

This is a real record from
`ruletaker/curriculum/ruletaker_symbolic_curriculum_v1.jsonl` — the same "cat
needs the cat" theory from §1, now with the oracle's step list attached:

```json
{
  "question": "The cat chases the cow. The cat is big. ... If someone is big
               and they chase the cat then they visit the cat. If someone
               visits the cat then they need the cat.\nQuestion: The cat needs
               the cat.",
  "family_id": "ruletaker",
  "answer": "True",
  "steps": [
    "Given: cat is big.",
    "Given: cat chases cow.",
    "Given: cow visits cat.",
    "Apply rule [?X chases cow.; cow visits cat. => ?X chases cat.]: from cat
       chases cow. and cow visits cat. derive cat chases cat.",
    "Apply rule [?X is big.; ?X chases cat. => ?X visits cat.]: from cat is
       big. and cat chases cat. derive cat visits cat.",
    "Apply rule [?X visits cat. => ?X needs cat.]: from cat visits cat. derive
       cat needs cat.",
    "The query is: cat needs cat. This is established above; the answer is True."
  ],
  "meta": { "depth": 3, "n_steps": 7, "derived_count": 21 }
}
```

The `steps` are *monotonically orderable*: each step uses only facts that
earlier steps established. That property is the whole point — it is what lets a
training schedule "climb" the chain one step at a time.

### Step 4: progressive staging (forcing the reasoning into a latent geometry)

This is the mechanism the whole programme rests on, and it is worth stating
carefully because the easy description ("the model does the steps silently")
gets the point exactly backwards. Training proceeds in **stages**:

- **Stage 0:** the model sees the question *and the full written step list*,
  and learns to produce the answer with all the reasoning spelled out in text.
- **Each later stage:** the *earliest still-textual* step is **withdrawn** from
  the text and replaced by a small fixed-size block of continuous internal
  "latent" slots (the programme uses **K = 4** slots, held fixed; staging
  changes *how many textual steps are removed*, not the number of slots). The
  model can no longer read that step; to still reach the right answer it must
  reconstruct what that step contributed *inside its own continuous internal
  representation*.
- By the final stage, every step **up to the configured cap** (here six) has
  been withdrawn (chains longer than the cap keep their *tail* steps as text —
  standard behaviour, by design, not a defect). What is left is the question in,
  the answer out, and the entire derivation in between living as internal
  structure.

Here is the part that matters. The fixed workspace does **not** grow as more
steps are withdrawn — K stays at 4 while the number of hidden reasoning steps
climbs. So the model cannot be storing "step 1's sentence, then step 2's
sentence, …" in separate slots and reciting them. The only representation that
fits a multi-step proof into a small fixed continuous space is a **single
coherent geometric structure** — one where the facts, the rules that fire on
them, and the multi-hop conclusion are arranged as mutually consistent
positions and directions, and "doing the reasoning" is moving through that
structure rather than emitting a list. The withdrawal schedule is what *forces*
this structure to self-organise: each removed step takes away a textual crutch
and leaves geometry as the only thing that can carry the load. (The programme
shows independently that this same fixed K=4 workspace holds 10–12-link
reasoning — strong evidence the encoding is genuinely holistic, not
one-slot-per-step.)

This is why the central finding (paper §3.5) is so pointed: *the written steps
alone do nothing*. The very same correct chain, left fully visible as text,
does **not** produce the capability — it stalls near baseline. Capability
appears only when the text is progressively removed and the geometry is forced
to form. The content is necessary fuel; the staged withdrawal is the engine
that converts it; fuel without the engine does no work, and — the
counter-intuitive part — supplying *more* of the fuel as explicit text (the
control run) actively prevents the engine from being needed and so never builds
the capability at all. That is the concrete sense in which this work cuts
against "reasoning = more discrete steps + more scale": more discrete steps,
held visible, was the *failing* condition. This is also why the teacher had to
be the symbolic logic engine and not a language model: only cleanly separated,
correctly-ordered steps give the withdrawal schedule well-defined rungs to
remove one at a time; prose "steps" do not come apart into a ladder, so there
is nothing clean to withdraw and no pressure toward a coherent geometry.

### Step 5: protecting what was already learned (the anchor stream)

The latent reasoner already knows other operations (an internal six-task
battery). Learning RuleTaker must not erase them. So during RuleTaker training,
**10% of the training stream is replayed examples of the older operations** —
the "Golden Anchor." That 10% is a *fixed constant*, deliberately not tuned: as
more operations are folded in over time, that fixed 10% gets split thinner per
operation, and the point at which it can no longer hold everything is precisely
the signal we want — it shows the model's capacity limit instead of hiding it.

### Where the selection principle holds, and where it stops

The principle is one sentence: a family can be staged iff its reasoning can be
emitted as discrete, locally-licensed, monotonically-orderable steps. Each
family sits where it does because of *which of those properties is in
question*:

- **ProofWriter** keeps discreteness and ordering but breaks *locality*: the
  negation-as-failure rung's warrant is the global absence of a derivation, not
  two prior lines. Staging it requires manufacturing a local-looking rung out
  of a meta-fact, and the open question is whether absence survives being
  carried in the latent geometry (§2).
- **CLUTRR** has soundness *and* locality for free (the chain is supplied;
  composition is a two-into-one local step). Only orientation has to be
  redone. It therefore isolates a different question entirely — whether the
  geometry carries a relation-*rewrite* step as well as a fact-accumulation one
  (§3).
- **BoolQ and LogiQA** are where the principle's premise fails outright.
  BoolQ is often one-hop — there is no multi-step ladder to stage, so the
  question is moot, not hard. LogiQA has no single family-wide operation to
  oraclize. The principled response is to decompose them into sub-operations
  that *do* have a sound, orderable structure and stage only those, reporting
  the residue — not to accept any answer-consistent explanation, which would
  re-import exactly the unsound-but-answer-correct shortcut the logic-engine
  teacher exists to exclude.

---

*Sources: all examples are pulled from real records in the files under
`Public Bench/{ruletaker,proofwriter,clutrr,boolq,logiqa}/`, lightly
abbreviated (long premises elided with `...`) — faithful excerpts, not
byte-exact dumps. The RuleTaker numbers and the "structure is inert without its
transducer" finding are [Paper 14](../manuscripts/14.%20Oracle-Driven%20Progressive%20Latent%20Internalisation.md) §5.4–§5.5 and §3.5/§6.7.*
